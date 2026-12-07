// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

use std::borrow::Cow;
use std::fmt;
use std::ops::Range;
use std::sync::Arc;

use parking_lot::RwLock;
use vortex_array::ArrayRef;
use vortex_array::EmptyMetadata;
use vortex_array::IntoArray;
use vortex_array::VortexSessionExecute;
use vortex_array::aggregate_fn::AggregateFnRef;
use vortex_array::arrays::BoolArray;
use vortex_array::arrays::ConstantArray;
use vortex_array::arrays::StructArray;
use vortex_array::dtype::DType;
use vortex_array::dtype::Nullability;
use vortex_array::dtype::StructFields;
use vortex_array::scalar::Scalar;
use vortex_array::validity::Validity;
use vortex_buffer::BitBufferMut;
use vortex_error::VortexExpect;
use vortex_error::VortexResult;
use vortex_error::vortex_bail;
use vortex_error::vortex_ensure;
use vortex_error::vortex_err;
use vortex_expr::BoundExpression;
use vortex_expr::get_item;
use vortex_expr::or;
use vortex_expr::root;
use vortex_expr::stats::stat_fn::StatFn;
use vortex_expr::traversal::NodeExt;
use vortex_expr::traversal::Transformed;
use vortex_expr::traversal::TraversalOrder;
use vortex_functions::dynamic::DynamicExprUpdates;
use vortex_mask::Mask;
use vortex_session::VortexSession;
use vortex_session::registry::CachedId;

use crate::execution::operators::OnceSource;
use crate::execution::operators::UNBOUNDED;
use crate::execution::operators::WholeSource;
use crate::execution::pipeline::Chain;
use crate::execution::pipeline::Compiler;
use crate::execution::zone_map::ZoneMap;
use crate::execution::zone_map::stores_stat_of;
use crate::plan::Eval;
use crate::plan::EvalPlan;
use crate::plan::PackPlan;
use crate::plan::Plan;
use crate::plan::PlanId;
use crate::plan::PlanParts;
use crate::plan::PlanRef;
use crate::plan::PlanSlots;
use crate::plan::PlanVTable;
use crate::plan::optimizer::PlanParentReduceRule;
use crate::plan::optimizer::PlanReduceRule;

const DATA: usize = 0;

#[derive(Clone, Debug)]
struct ZonedPruningState {
    expression: BoundExpression,
    /// The dtype of the column the zones summarise, which the expression is bound to.
    column_dtype: DType,
    /// Which zones the expression proves can be pruned, shared by every execution of this plan.
    pruned_zones: Arc<PrunedZones>,
}

/// Which zones a pruning expression proves can be pruned, shared by every execution of a plan.
///
/// The zone table is read once and kept. An expression with dynamic comparisons, such as a top-N
/// bound an engine tightens during the scan, is proven again over the kept zones whenever one of
/// them changes, as the default scan's zoned reader does.
pub(crate) struct PrunedZones {
    updates: Option<DynamicExprUpdates>,
    /// The zones, and the pruned zones as of an update version.
    state: RwLock<Option<(ZoneMap, u64, Mask)>>,
}

impl PrunedZones {
    fn new(expression: &BoundExpression) -> Self {
        Self {
            updates: DynamicExprUpdates::new(expression),
            state: RwLock::new(None),
        }
    }

    fn version(&self) -> u64 {
        self.updates.as_ref().map_or(0, DynamicExprUpdates::version)
    }

    /// The pruned zones, proven again if a dynamic comparison changed, or `None` before any
    /// execution read the zones.
    pub(crate) fn get(
        &self,
        expression: &BoundExpression,
        session: &VortexSession,
    ) -> VortexResult<Option<Mask>> {
        let version = self.version();
        {
            let state = self.state.read();
            match &*state {
                None => return Ok(None),
                Some((_, proven, pruned)) if *proven >= version => return Ok(Some(pruned.clone())),
                Some(_) => {}
            }
        }
        let mut state = self.state.write();
        let Some((zones, proven, pruned)) = state.as_mut() else {
            return Ok(None);
        };
        if *proven < version {
            *pruned = zones.prune(expression, session)?;
            *proven = version;
        }
        Ok(Some(pruned.clone()))
    }

    /// Proves `expression` over `zones` and keeps both, unless another execution did first.
    pub(crate) fn init(
        &self,
        zones: ZoneMap,
        expression: &BoundExpression,
        session: &VortexSession,
    ) -> VortexResult<Mask> {
        let version = self.version();
        let pruned = zones.prune(expression, session)?;
        let mut state = self.state.write();
        if state.is_none() {
            *state = Some((zones, version, pruned.clone()));
        }
        Ok(pruned)
    }
}

impl fmt::Debug for PrunedZones {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("PrunedZones")
            .field("dynamic", &self.updates.is_some())
            .field("read", &self.state.read().is_some())
            .finish()
    }
}

/// One zone table of a [`Zoned`] plan: the number of rows each of its zones summarises and the
/// aggregate functions whose results it stores.
#[derive(Clone, Debug)]
pub struct ZoneTable {
    zone_len: u64,
    /// The aggregate functions whose results the zone table stores, in field order.
    aggregate_fns: Arc<[AggregateFnRef]>,
}

impl ZoneTable {
    /// Describes a table of zones of `zone_len` rows each, whose fields hold the results of
    /// `aggregate_fns`.
    pub fn new(zone_len: u64, aggregate_fns: Arc<[AggregateFnRef]>) -> Self {
        Self {
            zone_len,
            aggregate_fns,
        }
    }

    /// Returns the number of rows each zone summarises.
    pub fn zone_len(&self) -> u64 {
        self.zone_len
    }

    /// Returns the aggregate functions whose results the zone table stores.
    pub fn aggregate_fns(&self) -> &Arc<[AggregateFnRef]> {
        &self.aggregate_fns
    }
}

/// Zoned-plan-specific data.
#[derive(Clone, Debug)]
pub struct ZonedData {
    /// The zone tables in slot order: table `i` is slot `i + 1`. A pruning plan has one.
    zone_tables: Arc<[ZoneTable]>,
    pruning: Option<ZonedPruningState>,
}

/// Reads data alongside the zone statistics summarising it.
///
/// Each of its zone tables stores aggregate states supplied by the source adapter, for zones of
/// its own length. An expression containing abstract statistic functions rewrites it into one
/// pruning plan for each zone table that stores a statistic the expression reads. A pruning plan
/// has no data slot and retains only that zone table. A plan that reads the data is optimized to
/// its data child alone. Its slots are `[data, zones...]`, one for each zone table.
#[derive(Clone, Debug)]
pub struct Zoned;

/// A plan that pairs data with its zone statistics or represents a zone-backed pruning proof.
pub type ZonedPlan = Plan<Zoned>;

impl ZonedPlan {
    /// Pairs a data slot and one statistics slot for each of `zone_tables` with the description
    /// of each zone table.
    pub fn from_slots(
        dtype: DType,
        row_count: u64,
        slots: PlanSlots,
        zone_tables: Arc<[ZoneTable]>,
    ) -> Self {
        PlanParts {
            vtable: Zoned,
            dtype,
            row_count,
            slots,
            data: ZonedData {
                zone_tables,
                pruning: None,
            },
        }
        .into_typed()
    }

    /// Creates a zoned plan over `data` summarised by `zones` of `zone_len` rows each, whose
    /// fields hold the results of `aggregate_fns`.
    pub fn new(
        data: PlanRef,
        zones: PlanRef,
        zone_len: u64,
        aggregate_fns: Arc<[AggregateFnRef]>,
    ) -> Self {
        let dtype = data.dtype().clone();
        let row_count = data.row_count();
        Self::from_slots(
            dtype,
            row_count,
            [data, zones].into(),
            [ZoneTable::new(zone_len, aggregate_fns)].into(),
        )
    }

    /// Returns the zone tables in slot order. A pruning plan has one.
    pub fn zone_tables(&self) -> &[ZoneTable] {
        &self.data().zone_tables
    }

    /// Returns the dtype of the column the zones summarise, when this is a pruning plan.
    pub fn pruning_column_dtype(&self) -> Option<&DType> {
        self.data()
            .pruning
            .as_ref()
            .map(|state| &state.column_dtype)
    }

    /// Returns the cache of pruned zones shared by every execution of this pruning plan.
    pub(crate) fn pruned_zones(&self) -> Option<&Arc<PrunedZones>> {
        self.data()
            .pruning
            .as_ref()
            .map(|state| &state.pruned_zones)
    }

    /// Returns the plan producing the summarised data, unless this is a pruning plan.
    pub fn data_plan(&self) -> VortexResult<Option<PlanRef>> {
        self.slot(DATA)
    }

    /// Returns the plan producing the statistics of zone table `table`.
    pub fn zones_plan(&self, table: usize) -> VortexResult<PlanRef> {
        self.slot_required(table + 1)
    }

    /// Returns whether this plan represents a zone-backed pruning proof.
    pub fn is_pruning(&self) -> bool {
        self.data().pruning.is_some()
    }

    /// Returns the abstract pruning proof carried by this plan, when present.
    pub fn pruning_expression(&self) -> Option<&BoundExpression> {
        self.data().pruning.as_ref().map(|state| &state.expression)
    }

    /// The pruning plan that proves `expression` over zone table `table` of this data plan, or
    /// `None` if that table proves nothing: its zones have no rows, or it stores no statistic
    /// that `expression` reads, so it is never read.
    fn with_pruning(&self, table: usize, expression: &BoundExpression) -> Option<Self> {
        let zone_table = &self.data().zone_tables[table];
        if zone_table.zone_len == 0 {
            return None;
        }
        // A table whose statistics fail to bind is kept, so that it fails where it is evaluated.
        if !stores_stat_of(self.dtype(), &zone_table.aggregate_fns, expression).unwrap_or(true) {
            return None;
        }
        Some(
            PlanParts {
                vtable: Zoned,
                dtype: expression.dtype().clone(),
                row_count: self.row_count(),
                slots: [None, self.slots()[table + 1].clone()]
                    .into_iter()
                    .collect(),
                data: ZonedData {
                    zone_tables: [zone_table.clone()].into(),
                    pruning: Some(ZonedPruningState {
                        expression: expression.clone(),
                        column_dtype: self.dtype().clone(),
                        pruned_zones: Arc::new(PrunedZones::new(expression)),
                    }),
                },
            }
            .into_typed(),
        )
    }
}

impl PlanVTable for Zoned {
    type PlanData = ZonedData;
    type Metadata = EmptyMetadata;

    fn id(&self) -> PlanId {
        static ID: CachedId = CachedId::new("vortex.plan.zoned");
        *ID
    }

    fn fmt(plan: &Plan<Self>, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(expression) = plan.pruning_expression() {
            write!(formatter, " prune={expression}")?;
        }
        Ok(())
    }

    fn metadata(_plan: &Plan<Self>) -> Option<Self::Metadata> {
        None
    }

    fn with_slots(
        plan: &Plan<Self>,
        slots: &PlanSlots,
        data: &mut Self::PlanData,
    ) -> VortexResult<()> {
        slots.check_len("Zoned", 1 + data.zone_tables.len())?;
        if slots.iter().skip(1).any(Option::is_none) {
            vortex_bail!("Zoned plan has no zones child");
        }
        if plan.is_pruning() {
            if slots[DATA].is_some() {
                vortex_bail!("Zoned pruning plan has a data child");
            }
            // New zones may prove different zones, so the proof of the old ones is not kept.
            if let Some(state) = &mut data.pruning {
                state.pruned_zones = Arc::new(PrunedZones::new(&state.expression));
            }
            return Ok(());
        }

        let data = slots.required(DATA)?;
        if data.dtype() != plan.dtype() || data.row_count() != plan.row_count() {
            vortex_bail!("Zoned data child shape does not match the plan output");
        }
        Ok(())
    }

    fn slot_name(plan: &Plan<Self>, slot: usize) -> Cow<'_, str> {
        match slot {
            DATA => Cow::Borrowed("data"),
            _ if plan.zone_tables().len() == 1 => Cow::Borrowed("zones"),
            _ => Cow::Owned(format!("zones_{}", slot - 1)),
        }
    }

    /// A data plan compiles as its data child. A pruning plan whose zones an earlier execution
    /// proved emits the expanded result; otherwise it collects the whole zone table, proves the
    /// expression over it, keeps the result, and emits it expanded to the selected rows.
    fn compile(
        plan: &Plan<Self>,
        rows: Range<u64>,
        mask: &Mask,
        compiler: &mut Compiler<'_>,
    ) -> VortexResult<Option<Chain>> {
        if !plan.is_pruning() {
            let Some(data) = plan.data_plan()? else {
                vortex_bail!("Zoned plan has no data child");
            };
            return compiler.compile(&data, rows, mask);
        }
        if mask.all_false() {
            return Ok(None);
        }
        let expression = plan
            .pruning_expression()
            .ok_or_else(|| vortex_err!("Zoned pruning plan has no expression"))?;
        if let Some(pruned) = pruned_zones(plan)?.get(expression, compiler.session())? {
            return Ok(Some(Chain::new(OnceSource::new(expand_zones(
                plan, &rows, mask, &pruned,
            )?))));
        }
        let zones = plan.zones_plan(0)?;
        let count = usize::try_from(zones.row_count())?;
        let Some(chain) = compiler.compile(&zones, 0..zones.row_count(), &Mask::new_true(count))?
        else {
            vortex_bail!("Zoned pruning plan has an empty zone table");
        };
        let zoned = plan.clone();
        let mask = mask.clone();
        let source = WholeSource::new(zones.dtype().clone(), move |table, cx| {
            let pruned = prune_zones(&zoned, cx.session(), table)?;
            expand_zones(&zoned, &rows, &mask, &pruned)
        });
        Ok(Some(compiler.join_with(vec![chain], |_| UNBOUNDED, source)))
    }
}

/// The zone table of a pruning `plan`.
fn pruning_table(plan: &ZonedPlan) -> VortexResult<&ZoneTable> {
    match plan.zone_tables() {
        [zone_table] if plan.is_pruning() => Ok(zone_table),
        _ => vortex_bail!("Zone pruning needs a pruning plan"),
    }
}

/// The per-zone results kept on a pruning `plan`.
fn pruned_zones(plan: &ZonedPlan) -> VortexResult<&Arc<PrunedZones>> {
    plan.pruned_zones()
        .ok_or_else(|| vortex_err!("Zone pruning needs a pruning plan"))
}

/// Builds the zone map from the zone table and proves the expression over it, one value per
/// zone, keeping both on the plan.
fn prune_zones(plan: &ZonedPlan, session: &VortexSession, table: ArrayRef) -> VortexResult<Mask> {
    let table = table.execute::<StructArray>(&mut session.create_execution_ctx())?;
    let (Some(expression), Some(column_dtype)) =
        (plan.pruning_expression(), plan.pruning_column_dtype())
    else {
        vortex_bail!("Zone pruning needs a pruning plan");
    };
    let zone_table = pruning_table(plan)?;
    let zone_map = ZoneMap::try_new(
        column_dtype.clone(),
        table,
        Arc::clone(zone_table.aggregate_fns()),
        zone_table.zone_len(),
        plan.row_count(),
    )?;
    pruned_zones(plan)?.init(zone_map, expression, session)
}

/// Expands the per-zone result to one value per row of `rows` that `mask` selects.
///
/// Every row of a zone shares the zone's value, so the rows are filled a zone at a time and the
/// selection is applied once at the end.
fn expand_zones(
    plan: &ZonedPlan,
    rows: &Range<u64>,
    mask: &Mask,
    pruned: &Mask,
) -> VortexResult<ArrayRef> {
    let zone_len = pruning_table(plan)?.zone_len();
    let start_zone = usize::try_from(rows.start / zone_len)?;
    let end_zone = usize::try_from(rows.end.div_ceil(zone_len))?;
    vortex_ensure!(
        end_zone <= pruned.len(),
        "Zoned pruning mask has {} zones, fewer than required {end_zone} for rows {rows:?}",
        pruned.len()
    );
    let selected_zones = pruned.slice(start_zone..end_zone);
    if selected_zones.all_true() || selected_zones.all_false() {
        let scalar = Scalar::from(selected_zones.all_true()).cast(plan.dtype())?;
        return Ok(ConstantArray::new(scalar, mask.true_count()).into_array());
    }
    let mut bits = BitBufferMut::with_capacity(mask.len());
    let mut row = rows.start;
    while row < rows.end {
        let zone = usize::try_from(row / zone_len).vortex_expect("zone index must fit in usize");
        let zone_end = (row / zone_len).saturating_add(1).saturating_mul(zone_len);
        let end = zone_end.min(rows.end);
        bits.append_n(
            pruned.value(zone),
            usize::try_from(end - row).vortex_expect("zone rows must fit in usize"),
        );
        row = end;
    }
    let validity = if plan.dtype().is_nullable() {
        Validity::AllValid
    } else {
        Validity::NonNullable
    };
    let array = BoolArray::try_new(bits.freeze(), validity)?.into_array();
    if mask.all_true() {
        return Ok(array);
    }
    array.filter(mask.clone())
}

/// Rewrites an abstract statistic expression over a zoned plan into a pruning plan for each zone
/// table that stores a statistic the expression reads. A row is pruned if any of them prunes it.
///
/// If no zone table does, the expression stays as it is.
#[derive(Debug)]
pub(crate) struct ExpressionZonedRule;

impl PlanParentReduceRule<Zoned> for ExpressionZonedRule {
    type Parent = Eval;

    fn reduce_parent(
        &self,
        child: &ZonedPlan,
        parent: &Plan<Eval>,
        _child_idx: usize,
        _session: &VortexSession,
    ) -> VortexResult<Option<PlanRef>> {
        if child.is_pruning() || !is_zone_pruning(parent)? {
            return Ok(None);
        }
        let pruning = (0..child.zone_tables().len())
            .filter_map(|table| child.with_pruning(table, parent.expression()))
            .map(Plan::into_plan)
            .collect();
        any_of(pruning, parent.dtype(), parent.row_count())
    }
}

/// A plan that is true on the rows where any of `plans` is, each a boolean plan of `dtype` over
/// `row_count` rows. Returns `None` if there are no plans.
fn any_of(mut plans: Vec<PlanRef>, dtype: &DType, row_count: u64) -> VortexResult<Option<PlanRef>> {
    if plans.len() <= 1 {
        return Ok(plans.pop());
    }
    let names: Vec<_> = (0..plans.len()).map(|idx| idx.to_string()).collect();
    let fields = StructFields::from_iter(names.iter().map(|name| (name.as_str(), dtype.clone())));
    let any = names
        .iter()
        .map(|name| get_item(name.as_str(), root()))
        .reduce(or)
        .vortex_expect("there are several plans")
        .bind(&DType::Struct(fields.clone(), Nullability::NonNullable))?;
    let pack = PackPlan::try_new(fields, Nullability::NonNullable, row_count, plans, None)?;
    Ok(Some(EvalPlan::try_new(any, pack.into_plan())?.into_plan()))
}

/// Checks whether `expression` contains a [`StatFn`] node and whether any `root()` appears
/// outside a [`StatFn`] subtree.
fn inspect_stat_refs(expression: &BoundExpression) -> VortexResult<(bool, bool)> {
    let mut contains_stat = false;
    let mut contains_root = false;
    expression.clone().transform_down(|node| {
        if node
            .as_scalar()
            .is_some_and(|scalar_fn| scalar_fn.is::<StatFn>())
        {
            contains_stat = true;
            return Ok(Transformed {
                value: node,
                order: TraversalOrder::Skip,
                changed: false,
            });
        }
        contains_root |= node.is_root();
        Ok(Transformed::no(node))
    })?;
    Ok((contains_stat, contains_root))
}

/// Whether `expression` contains any unresolved [`StatFn`] node.
pub(crate) fn contains_stat_fn(expression: &BoundExpression) -> VortexResult<bool> {
    Ok(inspect_stat_refs(expression)?.0)
}

/// Whether `eval` is a boolean expression over abstract statistics alone, which a zone table can
/// prune without reading the data it summarises.
pub fn is_zone_pruning(eval: &Plan<Eval>) -> VortexResult<bool> {
    let (contains_stat, contains_root) = inspect_stat_refs(eval.expression())?;
    Ok(eval.dtype().is_boolean() && contains_stat && !contains_root)
}

/// Replaces a zoned data plan by its data: a scan reads the data through it and never its zone
/// table. Pruning plans are derived from the filter over the lowered plan before this runs, so
/// an optimized plan carries a zone table only where a pruning plan reads it.
#[derive(Debug)]
pub(crate) struct ZonedDataRule;

impl PlanReduceRule<Zoned> for ZonedDataRule {
    fn reduce(
        &self,
        plan: &Plan<Zoned>,
        _session: &VortexSession,
    ) -> VortexResult<Option<PlanRef>> {
        plan.data_plan()
    }
}

#[cfg(test)]
mod tests;
