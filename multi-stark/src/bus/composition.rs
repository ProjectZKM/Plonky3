//! Bus family of the shared AIR sumcheck, binding product-GKR leaf claims to committed traces.
//!
//! For each direction, ProductGKR leaves a claim `L(q)`. This family proves
//! `L(q) - 1` equals the weighted sum of the rowwise bus factors minus one.
//! Short tables are lifted with `eq(prefix, 1^k)`, whose Boolean-cube sum is one.
//!
//! The family runs inside the zerocheck sumcheck, over the same cube and challenges.
//! Its terminal expression is checked against the same openings the AIR constraints read.
//!
//! Wide affine declarations sharing an activation combine their weighted factors before
//! projecting into separate factor and activation tables.
//! Projection is used only when those full-height tables fit within the generic path's first
//! half-height fold. Other declarations read their committed columns or period vectors in place.
//!
//! On the generic host path, Boolean columns stay packed through their first four active folds.
//! They are then materialized at one sixteenth of the original height. Dense and periodic
//! columns materialize at their first active fold. Dormant tables stay in place.
//!
//! The generic path keeps row selectors in closed form; affine projections absorb them.
//!
//! Every value is computed in the zerocheck backend's representation field `R`, which is
//! isomorphic to the challenge field. Challenges cross into `R` once and round polynomials
//! cross back once, so the composition is the one computed in the challenge field.

use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::vec;
use alloc::vec::Vec;

use hashbrown::HashMap;
use hashbrown::hash_map::Entry;
use p3_bus::{
    AffineForm, BusActivation, BusAffineExpression, BusDirection, BusEvaluation,
    BusReductionOutput,
};
use p3_field::{Algebra, ExtensionField, Field};
use p3_maybe_rayon::prelude::*;
use p3_multilinear_util::point::Point;
use p3_multilinear_util::poly::Poly;
use p3_sumcheck::generic_degree::{RoundPolyInterpolator, RoundProver};
use p3_sumcheck::layout::{ColumnView, Table};

use crate::bus::BusContext;
use crate::selectors::BoundaryEvals;

/// One AIR's affine bus terms held by a device: the factor and selector of every term at
/// every row of the AIR's table, the equality weights of the product point's row variables,
/// and each term's coefficient.
pub trait DeviceBusTerms<EF>: Send + Sync {
    /// Each term's claim: the sum over the rows of the equality weight times the factor
    /// less one times the selector, without the term's coefficient.
    fn row_claims(&self) -> Vec<EF>;

    /// The AIR's body at each interpolation node of the current round: the sum over the row
    /// pairs of the interpolated equality weight times the sum over the terms of the
    /// coefficient times the interpolated factor less one times the interpolated selector.
    fn round(&self, nodes: &[EF]) -> Vec<EF>;

    /// Bind the current row variable to `challenge`.
    fn fold(&mut self, challenge: EF);
}

/// A device that holds the committed tables and takes every AIR's bus terms.
///
/// With a device the whole bus family runs on it: every declaration must be affine in its
/// AIR's cells, and nothing is evaluated on the host.
pub trait BusFamilyDevice<F, EF>: Send + Sync {
    /// The terms on the device.
    fn terms(&self, spec: BusTermsSpec<F, EF>) -> Box<dyn DeviceBusTerms<EF>>;
}

/// One AIR's affine bus terms as a device evaluates them.
#[derive(Clone, Debug)]
pub struct BusTermsSpec<F, EF> {
    /// The instance whose committed table the terms read.
    pub instance: usize,
    /// The table has `1 << log_height` rows.
    pub log_height: usize,
    /// The product point's row variables, whose equality weights the claims carry.
    pub point: Vec<EF>,
    /// Each term's factor form, selector form and coefficient.
    pub terms: Vec<(AffineForm<EF>, Option<AffineForm<EF>>, EF)>,
    /// The AIR's public values, which the forms are already resolved against.
    pub public_values: Vec<F>,
}

/// Prover state for the mixed-height bus composition polynomial.
pub(crate) struct BusCompositionProver<'a, F: Field, EF: ExtensionField<F>, R> {
    /// Checked declarations and physical layout used by every evaluation.
    context: &'a BusContext<F, EF>,
    /// Tuple equality coefficients sampled after commitment.
    fingerprint_weights: Vec<R>,
    /// Random tuple-fingerprint shift.
    offset: R,
    /// Product-GKR anchor, shared by the suffix equality polynomials of every AIR.
    equality_point: Vec<R>,
    /// Source columns and selectors grouped once per AIR.
    airs: Vec<AirState<'a, F, R>>,
    /// Each AIR's terms on the device, aligned with `airs`; all of them when a device is given.
    device_terms: Vec<Option<Box<dyn DeviceBusTerms<EF>>>>,
    /// Maximum round degree, derived once from the public plan.
    degree: usize,
    /// Number of global variables already bound.
    round: usize,
    /// The challenge field's isomorphism into the representation field.
    to_repr: fn(EF) -> R,
    /// The representation field's isomorphism back into the challenge field.
    from_repr: fn(R) -> EF,
}

/// One bus term evaluated from an AIR's shared folded columns.
struct CompositionTerm<R> {
    /// Coordinates of the symbolic declaration in the bus context.
    owner: p3_bus::BusBlockOwner,
    /// Named bus selecting the tuple-domain slots.
    bus: usize,
    /// Fixed coefficient from direction batching and ProductGKR block selection.
    coefficient: R,
    /// Cube sum of the unweighted row composition before this AIR activates.
    row_claim: R,
}

/// Separate multilinears for a weighted affine factor difference and its activation.
struct ProjectedTerm<R> {
    difference: Poly<R>,
    activation: Option<Poly<R>>,
}

/// Groups belonging to one AIR, with the fixed term coefficients already absorbed.
struct ProjectedAir<R> {
    groups: Vec<ProjectedTerm<R>>,
    /// Equality factors for row variables already bound by the shared sumcheck.
    equality_prefix: R,
    /// Weighted cube sum used while this AIR is dormant.
    row_claim: R,
}

/// Sparse weighted sum without repeatedly copying a growing coefficient vector.
struct AffineSum<R> {
    expression: BusAffineExpression<R>,
    columns: [BTreeMap<usize, R>; 3],
}

impl<R: Field> AffineSum<R> {
    fn new(mut expression: BusAffineExpression<R>, weight: R) -> Self {
        let columns = [
            core::mem::take(&mut expression.main),
            core::mem::take(&mut expression.preprocessed),
            core::mem::take(&mut expression.periodic),
        ]
        .map(|entries| {
            entries
                .into_iter()
                .map(|(column, coefficient)| (column, weight * coefficient))
                .collect()
        });
        expression.constant *= weight;
        expression.first_row *= weight;
        expression.last_row *= weight;
        expression.transition *= weight;
        Self {
            expression,
            columns,
        }
    }

    fn add(&mut self, expression: BusAffineExpression<R>, weight: R) {
        self.expression.constant += weight * expression.constant;
        self.expression.first_row += weight * expression.first_row;
        self.expression.last_row += weight * expression.last_row;
        self.expression.transition += weight * expression.transition;
        for (sum, entries) in self.columns.iter_mut().zip([
            expression.main,
            expression.preprocessed,
            expression.periodic,
        ]) {
            for (column, coefficient) in entries {
                *sum.entry(column).or_insert(R::ZERO) += weight * coefficient;
            }
        }
    }

    fn finish(mut self) -> BusAffineExpression<R> {
        for (entries, sum) in [
            &mut self.expression.main,
            &mut self.expression.preprocessed,
            &mut self.expression.periodic,
        ]
        .into_iter()
        .zip(self.columns)
        {
            *entries = sum
                .into_iter()
                .filter(|&(_, coefficient)| coefficient != R::ZERO)
                .collect();
        }
        self.expression
    }
}

impl<R: Field> ProjectedTerm<R> {
    fn at(&self, row: usize) -> R {
        let difference = self.difference.as_slice()[row];
        self.activation
            .as_ref()
            .map_or(difference, |poly| difference * poly.as_slice()[row])
    }

    fn fold(&mut self, challenge: R) {
        self.difference.fix_prefix_var_mut(challenge);
        if let Some(activation) = &mut self.activation {
            activation.fix_prefix_var_mut(challenge);
        }
    }
}

impl<R: Field> ProjectedAir<R> {
    /// Weighted body coefficients, before applying the current equality factor.
    fn round_coefficients(&self, equality: &Poly<R>) -> [R; 3] {
        let values = equality.as_slice();
        let half = values.len() / 2;
        let quadratic = self.groups.iter().any(|group| group.activation.is_some());
        let add = |mut sums: [R; 3], row: [R; 3]| {
            for (sum, value) in sums.iter_mut().zip(row) {
                *sum += value;
            }
            sums
        };
        let sums = (0..half)
            .into_par_iter()
            .map(|row| {
                let mut sums = [R::ZERO; 3];
                for group in &self.groups {
                    let difference = group.difference.as_slice();
                    let (low, high) = (difference[row], difference[row + half]);
                    if let Some(activation) = &group.activation {
                        let activation = activation.as_slice();
                        let (a_low, a_high) = (activation[row], activation[row + half]);
                        sums[0] += low * a_low;
                        sums[1] += high * a_high;
                        sums[2] += (high - low) * (a_high - a_low);
                    } else {
                        sums[0] += low;
                        sums[1] += high;
                    }
                }
                // The leading Boolean equality factor sums to one.
                let weight = values[row] + values[row + half];
                sums[0] *= weight;
                sums[1] *= weight;
                if quadratic {
                    sums[2] *= weight;
                }
                sums
            })
            .par_fold_reduce(|| [R::ZERO; 3], add, add);
        // The endpoint total at one contains all three monomial coefficients.
        [sums[0], sums[1] - sums[0] - sums[2], sums[2]]
    }
}

/// Number of active folds before a packed column is materialized.
const PACKED_COLUMN_FOLDS: usize = 4;
/// Number of prefix assignments represented by one subset mask.
const PREFIX_ASSIGNMENTS_PER_MASK: usize = u8::BITS as usize;

/// Subset sums of the bound row-prefix weights, shared by an AIR's packed columns.
struct PackedColumnFolds<R> {
    challenges: Vec<R>,
    subset_sums: Vec<Vec<R>>,
}

impl<R: Field> PackedColumnFolds<R> {
    /// Start with no bound variables and no lookup tables.
    fn new() -> Self {
        Self {
            challenges: Vec::new(),
            subset_sums: Vec::new(),
        }
    }

    /// Bind the next leading row variable and rebuild the subset sums of the prefix weights.
    fn bind(&mut self, challenge: R) {
        self.challenges.push(challenge);
        self.subset_sums = Point::new(self.challenges.clone())
            .equality_weights_msb()
            .chunks(PREFIX_ASSIGNMENTS_PER_MASK)
            .map(|weights| {
                let mut sums = R::zero_vec(1 << weights.len());
                for mask in 1..sums.len() {
                    sums[mask] = sums[mask & (mask - 1)] + weights[mask.trailing_zeros() as usize];
                }
                sums
            })
            .collect();
    }

    /// Evaluate a packed column at `row` in the cube left after binding the prefix.
    #[inline]
    fn value<F: Field>(&self, column: ColumnView<'_, F>, row: usize) -> R {
        let height = column.len() >> self.challenges.len();
        self.subset_sums
            .iter()
            .enumerate()
            .map(|(group, sums)| {
                let start = group * PREFIX_ASSIGNMENTS_PER_MASK * height + row;
                let assignments = sums.len().trailing_zeros();
                let mut mask = 0;
                for bit in 0..assignments as usize {
                    mask |= usize::from(column.boolean_bit(start + bit * height).unwrap()) << bit;
                }
                sums[mask]
            })
            .sum()
    }

    /// Whether the next source update should materialize the packed columns.
    fn materializes(&self) -> bool {
        self.challenges.len() == PACKED_COLUMN_FOLDS
    }
}

/// One source multilinear, kept in its original representation until materialized.
enum Source<'a, F: Field, EF> {
    /// A committed column, decoding Boolean words where the table packs them.
    Committed(ColumnView<'a, F>),
    /// A periodic column, which repeats its period vector down the whole table.
    ///
    /// The period is a power of two dividing the height, so row `r` reads entry `r mod period`.
    Periodic {
        /// Values of one period.
        period: Vec<F>,
        /// Rows of the table the column belongs to.
        height: usize,
    },
    /// The materialized column after binding some of its row variables.
    Folded(Poly<EF>),
}

impl<F: Field, EF: Field + Algebra<F>> Source<'_, F, EF> {
    /// The value at `row` before any packed folds, or after the column is materialized.
    #[inline]
    fn at(&self, row: usize) -> EF {
        match self {
            Self::Committed(column) => column.value(row).into(),
            Self::Periodic { period, .. } => period[row & (period.len() - 1)].into(),
            Self::Folded(poly) => poly.as_slice()[row],
        }
    }

    /// The line through rows `row` and `row + half` at `node`, including any packed prefix folds.
    #[inline]
    fn interpolate(
        &self,
        row: usize,
        half: usize,
        node: EF,
        packed_folds: Option<&PackedColumnFolds<EF>>,
    ) -> EF {
        if let (Self::Committed(column @ ColumnView::Boolean { .. }), Some(folds)) =
            (self, packed_folds)
        {
            let low = folds.value(*column, row);
            return if node == EF::ZERO {
                low
            } else {
                low + (folds.value(*column, row + half) - low) * node
            };
        }
        // Every round transmits node zero. Read its endpoint without loading the
        // other row or multiplying the column difference by zero.
        if node == EF::ZERO {
            return self.at(row);
        }
        match self {
            Self::Committed(column @ ColumnView::Boolean { .. }) => {
                let low = usize::from(column.boolean_bit(row).unwrap());
                let upper = row + half;
                let high = usize::from(column.boolean_bit(upper).unwrap());
                // The line through two bits has only these four possible values.
                [EF::ZERO, node, EF::ONE - node, EF::ONE][2 * low + high]
            }
            Self::Committed(column) => {
                let low = column.value(row);
                node * (column.value(row + half) - low) + low
            }
            Self::Periodic { period, .. } => {
                let mask = period.len() - 1;
                let low = period[row & mask];
                node * (period[(row + half) & mask] - low) + low
            }
            Self::Folded(poly) => {
                let values = poly.as_slice();
                values[row] + (values[row + half] - values[row]) * node
            }
        }
    }

    /// Bind the leading row variable, materializing a packed column only at its last packed fold.
    fn fold(&mut self, challenge: EF, packed_folds: Option<&PackedColumnFolds<EF>>) {
        let folded = match self {
            Self::Committed(column @ ColumnView::Boolean { .. }) => {
                let folds = packed_folds.expect("packed columns share their AIR's prefix folds");
                if !folds.materializes() {
                    return;
                }
                let column = *column;
                let height = column.len() >> PACKED_COLUMN_FOLDS;
                Poly::new(
                    (0..height)
                        .into_par_iter()
                        .map_collect_min_task_bytes(size_of::<EF>(), |row| {
                            folds.value(column, row)
                        }),
                )
            }
            Self::Committed(column) => {
                let column = *column;
                fold_in_half(column.len() / 2, challenge, |row| column.value(row))
            }
            Self::Periodic { period, height } => {
                let mask = period.len() - 1;
                fold_in_half(*height / 2, challenge, |row| period[row & mask])
            }
            Self::Folded(poly) => {
                poly.fix_prefix_var_mut(challenge);
                return;
            }
        };
        *self = Self::Folded(folded);
    }
}

/// Binds the leading variable of a base-field column of `2 * half` rows, read cell by cell.
fn fold_in_half<F, EF>(half: usize, challenge: EF, cell: impl Fn(usize) -> F + Sync) -> Poly<EF>
where
    F: Field,
    EF: Field + Algebra<F>,
{
    // One item reads a pair of column cells and writes one folded entry.
    Poly::new((0..half).into_par_iter().map_collect_min_task_bytes(
        2 * size_of::<F>() + size_of::<EF>(),
        |row| {
            let low = cell(row);
            challenge * (cell(row + half) - low) + low
        },
    ))
}

/// Source multilinears shared by every bus term owned by one AIR.
struct AirState<'a, F: Field, R> {
    /// Sources of the main columns this AIR's declarations read.
    main: Vec<Source<'a, F, R>>,
    /// Column index of each of those, and the declared width they are placed into.
    main_layout: (Vec<usize>, usize),
    /// Sources of the preprocessed columns this AIR's declarations read.
    preprocessed: Vec<Source<'a, F, R>>,
    /// Column index of each of those, and the declared width they are placed into.
    preprocessed_layout: (Vec<usize>, usize),
    /// Sources of the periodic columns this AIR's declarations read.
    periodic: Vec<Source<'a, F, R>>,
    /// Column index of each of those, and the declared width they are placed into.
    periodic_layout: (Vec<usize>, usize),
    /// Folded boundary-selector values at the bound row variables.
    boundary: BoundaryEvals<R>,
    /// Equality polynomial anchored at the ProductGKR row point. Projected AIRs keep
    /// its unbound factors normalized; generic AIRs include the bound prefix here.
    equality: Poly<R>,
    /// Bus terms emitted by this AIR.
    terms: Vec<CompositionTerm<R>>,
    /// Optional compact affine representation, grouped by exact activation expression.
    projected: Option<ProjectedAir<R>>,
    /// Bound row prefix of generic packed columns, released when they materialize.
    packed_folds: Option<PackedColumnFolds<R>>,
    /// Number of global prefix variables absent from this AIR table.
    unused_prefix: usize,
    /// Evaluation of the fixed all-one-vertex selector on bound prefix coordinates.
    prefix_evaluation: R,
    /// Public inputs read by this block's symbolic expressions.
    public_values: Vec<F>,
}

impl<F, R> AirState<'_, F, R>
where
    F: Field,
    R: Field + Algebra<F>,
{
    /// Bind one active row variable, starting the packed prefix at the first active fold.
    fn fold_sources(&mut self, challenge: R, first_active_fold: bool) {
        if first_active_fold
            && self
                .main
                .iter()
                .chain(&self.preprocessed)
                .any(|source| matches!(source, Source::Committed(ColumnView::Boolean { .. })))
        {
            self.packed_folds = Some(PackedColumnFolds::new());
        }
        if let Some(folds) = &mut self.packed_folds {
            folds.bind(challenge);
        }
        for source in self
            .main
            .iter_mut()
            .chain(&mut self.preprocessed)
            .chain(&mut self.periodic)
        {
            source.fold(challenge, self.packed_folds.as_ref());
        }
        if self
            .packed_folds
            .as_ref()
            .is_some_and(PackedColumnFolds::materializes)
        {
            self.packed_folds = None;
        }
        self.boundary.apply(challenge);
        self.equality.fix_prefix_var_mut(challenge);
    }

    /// Hand every term of this AIR to `device`, which reads the committed table it holds.
    ///
    /// # Panics
    /// Panics if a declaration is not affine in the AIR's cells: with a device the bus family
    /// never falls back to the host.
    #[allow(clippy::too_many_arguments)]
    fn device_terms<EF: ExtensionField<F>>(
        &mut self,
        device: &dyn BusFamilyDevice<F, EF>,
        context: &BusContext<F, EF>,
        output: &BusReductionOutput<EF>,
        instance: usize,
        log_height: usize,
        point: &[EF],
        to_repr: fn(EF) -> R,
        from_repr: fn(R) -> EF,
    ) -> Box<dyn DeviceBusTerms<EF>> {
        let weights = output.challenges.fingerprint_weights();
        let offset = output.challenges.offset;
        let terms = self
            .terms
            .iter()
            .map(|term| {
                let factor = context
                    .plan()
                    .compile_factor(
                        term.bus,
                        context.interaction(term.owner),
                        &weights,
                        offset,
                    )
                    .expect("a checked bus plan compiles against its own declarations")
                    .affine(&self.public_values)
                    .expect("a planned expression resolves its public inputs")
                    .unwrap_or_else(|| {
                        panic!(
                            "bus declaration {:?} of AIR {instance} is not affine in its cells; \
                             the device bus family has no host path",
                            term.owner
                        )
                    });
                let (factor, selector) = AffineForm::of_factor(&factor);
                (factor, selector, from_repr(term.coefficient))
            })
            .collect::<Vec<_>>();
        let device_terms = device.terms(BusTermsSpec {
            instance,
            log_height,
            point: point.to_vec(),
            terms,
            public_values: self.public_values.clone(),
        });
        for (term, claim) in self.terms.iter_mut().zip(device_terms.row_claims()) {
            term.row_claim = to_repr(claim);
        }
        self.main = Vec::new();
        self.preprocessed = Vec::new();
        self.periodic = Vec::new();
        device_terms
    }

    /// Project only when every declaration is affine and the retained tables are no larger
    /// than the generic path's first fold. Count actual source columns, not declared widths.
    fn initialize_projection<EF: ExtensionField<F>>(
        &mut self,
        context: &BusContext<F, EF>,
        fingerprint_weights: &[R],
        offset: R,
    ) {
        let sources = self.main.len() + self.preprocessed.len() + self.periodic.len();
        let mut always = false;
        let mut conditional = false;
        for term in &self.terms {
            if matches!(
                context.interaction(term.owner).activation,
                BusActivation::Always
            ) {
                always = true;
            } else {
                conditional = true;
            }
        }
        let minimum_projections = usize::from(always) + 2 * usize::from(conditional);
        // Poly folding retains its allocation, so compare full projected capacity to
        // half-height source capacity. A one-row table never needs a source fold.
        if self.equality.as_slice().len() == 1 || minimum_projections > sources / 2 {
            return;
        }
        let affine = |term: &CompositionTerm<R>| {
            context
                .plan()
                .compile_factor(
                    term.bus,
                    context.interaction(term.owner),
                    fingerprint_weights,
                    offset,
                )
                .expect("a checked bus plan compiles against its own declarations")
                .affine(&self.public_values)
                .expect("a planned expression resolves its public inputs")
        };
        if let [term] = self.terms.as_slice() {
            let Some(mut factor) = affine(term) else {
                return;
            };
            // With no terms to combine, skip sparse aggregation and weight
            // whichever is shorter: the affine coefficients or the row table.
            let expression = &mut factor.factor_minus_one;
            let scale_rows = self.equality.as_slice().len()
                < expression.main.len()
                    + expression.preprocessed.len()
                    + expression.periodic.len()
                    + 4;
            if !scale_rows && term.coefficient != R::ONE {
                for coefficient in [
                    &mut expression.constant,
                    &mut expression.first_row,
                    &mut expression.last_row,
                    &mut expression.transition,
                ] {
                    *coefficient *= term.coefficient;
                }
                for (_, coefficient) in expression
                    .main
                    .iter_mut()
                    .chain(&mut expression.preprocessed)
                    .chain(&mut expression.periodic)
                {
                    *coefficient *= term.coefficient;
                }
            }
            let mut difference = self.materialize_affine(&factor.factor_minus_one);
            if scale_rows && term.coefficient != R::ONE {
                for value in difference.as_mut_slice() {
                    *value *= term.coefficient;
                }
            }
            self.projected = Some(ProjectedAir {
                equality_prefix: R::ONE,
                groups: vec![ProjectedTerm {
                    difference,
                    activation: factor
                        .activation
                        .as_ref()
                        .map(|expression| self.materialize_affine(expression)),
                }],
                row_claim: R::ZERO,
            });
            self.periodic.clear();
            return;
        }
        // All terms share this AIR's row point. For each identical activation S,
        // sum_i c_i * eq * D_i * S = eq * (sum_i c_i * D_i) * S.
        // Keep None distinct from Some(1), and retain even zero aggregate groups:
        // the table count can only increase, so exceeding the bound can abort early.
        let mut groups = HashMap::new();
        let mut projections = 0;
        for term in &self.terms {
            let Some(factor) = affine(term) else {
                return;
            };
            let index = groups.len();
            match groups.entry(factor.activation) {
                Entry::Occupied(mut entry) => {
                    let (_, difference): &mut (usize, AffineSum<R>) = entry.get_mut();
                    difference.add(factor.factor_minus_one, term.coefficient);
                }
                Entry::Vacant(entry) => {
                    projections += 1 + usize::from(entry.key().is_some());
                    if projections > sources / 2 {
                        return;
                    }
                    entry.insert((
                        index,
                        AffineSum::new(factor.factor_minus_one, term.coefficient),
                    ));
                }
            }
        }
        // Never let hash iteration order determine evaluation order. No source is
        // changed until every declaration passes extraction and the storage bound.
        let mut groups = groups.into_iter().collect::<Vec<_>>();
        groups.sort_unstable_by_key(|(_, (index, _))| *index);
        self.projected = Some(ProjectedAir {
            equality_prefix: R::ONE,
            groups: groups
                .into_iter()
                .map(|(activation, (_, difference))| ProjectedTerm {
                    difference: self.materialize_affine(&difference.finish()),
                    activation: activation
                        .as_ref()
                        .map(|expression| self.materialize_affine(expression)),
                })
                .collect(),
            row_claim: R::ZERO,
        });
        // Borrowed committed views cost no column buffers. Period vectors are owned.
        self.periodic.clear();
    }

    /// Evaluate one affine expression on the AIR's own Boolean cube, column by column.
    fn materialize_affine(&self, expression: &BusAffineExpression<R>) -> Poly<R> {
        let height = self.equality.as_slice().len();
        let mut values = vec![expression.constant + expression.transition; height];
        values[0] += expression.first_row;
        values[height - 1] += expression.last_row - expression.transition;
        for (coefficients, sources, indices) in [
            (&expression.main, &self.main, &self.main_layout.0),
            (
                &expression.preprocessed,
                &self.preprocessed,
                &self.preprocessed_layout.0,
            ),
            (
                &expression.periodic,
                &self.periodic,
                &self.periodic_layout.0,
            ),
        ] {
            for &(index, coefficient) in coefficients {
                let source = &sources[indices
                    .binary_search(&index)
                    .expect("an affine leaf is a planned source")];
                match source {
                    Source::Committed(column @ ColumnView::Boolean { .. }) => {
                        // Packed bits select a coefficient without a representation-field product.
                        let lookup = [R::ZERO, coefficient];
                        for (word_index, chunk) in values.chunks_mut(64).enumerate() {
                            let mut bits = column.boolean_word(word_index).unwrap();
                            for value in chunk {
                                *value += lookup[(bits & 1) as usize];
                                bits >>= 1;
                            }
                        }
                    }
                    Source::Committed(column) => {
                        for (row, value) in values.iter_mut().enumerate() {
                            *value += coefficient * column.value(row);
                        }
                    }
                    Source::Periodic { period, .. } => {
                        let mask = period.len() - 1;
                        for (row, value) in values.iter_mut().enumerate() {
                            *value += coefficient * period[row & mask];
                        }
                    }
                    Source::Folded(_) => unreachable!("projection precedes every fold"),
                }
            }
        }
        Poly::new(values)
    }

    /// Compute initial cube sums in one pass over this AIR's active representation.
    ///
    /// The result is read only while the global prefix is still ahead of this table.
    fn initialize_claims<EF: ExtensionField<F>>(
        &mut self,
        context: &BusContext<F, EF>,
        fingerprint_weights: &[R],
        offset: R,
    ) {
        let height = self.equality.as_slice().len();

        if let Some(projected) = &mut self.projected {
            projected.row_claim = (0..height)
                .into_par_iter()
                .map(|row| {
                    self.equality.as_slice()[row]
                        * projected
                            .groups
                            .iter()
                            .map(|group| group.at(row))
                            .sum::<R>()
                })
                .sum();
            return;
        }

        // Slot placement is settled once per term, outside the row loop below.
        let factors = self
            .terms
            .iter()
            .map(|term| {
                context
                    .plan()
                    .compile_factor(
                        term.bus,
                        context.interaction(term.owner),
                        fingerprint_weights,
                        offset,
                    )
                    .expect("a checked bus plan compiles against its own declarations")
            })
            .collect::<Vec<_>>();

        let main_polys = &self.main;
        let (main_indices, main_width) = (&self.main_layout.0, self.main_layout.1);
        let fixed_polys = &self.preprocessed;
        let (fixed_indices, fixed_width) =
            (&self.preprocessed_layout.0, self.preprocessed_layout.1);
        let periodic_polys = &self.periodic;
        let (periodic_indices, periodic_width) = (&self.periodic_layout.0, self.periodic_layout.1);
        let equality = &self.equality;
        let public_values = &self.public_values;
        let claims = (0..height)
            .into_par_iter()
            .par_fold_reduce(
                || {
                    (
                        R::zero_vec(factors.len()),
                        R::zero_vec(main_width),
                        R::zero_vec(fixed_width),
                        R::zero_vec(periodic_width),
                        Vec::new(),
                    )
                },
                |(mut claims, mut main, mut preprocessed, mut periodic, mut scratch), row| {
                    // Unread columns keep their zero, which no planned expression names.
                    for (&index, column) in main_indices.iter().zip(main_polys) {
                        main[index] = column.at(row);
                    }
                    for (&index, column) in fixed_indices.iter().zip(fixed_polys) {
                        preprocessed[index] = column.at(row);
                    }
                    for (&index, column) in periodic_indices.iter().zip(periodic_polys) {
                        periodic[index] = column.at(row);
                    }
                    let boundary = BoundaryEvals::from_row(row, height);
                    let evaluation = BusEvaluation {
                        main: &main,
                        preprocessed: &preprocessed,
                        public: public_values,
                        periodic: &periodic,
                        is_first_row: boundary.first,
                        is_last_row: boundary.last,
                        is_transition: boundary.transition,
                    };
                    let weight = equality.as_slice()[row];
                    for (claim, factor) in claims.iter_mut().zip(&factors) {
                        let value = factor
                            .evaluate::<R>(&mut scratch, evaluation)
                            .expect("a planned expression resolves against its owning table");
                        *claim += weight * (value - R::ONE);
                    }
                    (claims, main, preprocessed, periodic, scratch)
                },
                |(mut left, main, preprocessed, periodic, scratch), (right, ..)| {
                    for (claim, partial) in left.iter_mut().zip(right) {
                        *claim += partial;
                    }
                    (left, main, preprocessed, periodic, scratch)
                },
            )
            .0;

        for (term, claim) in self.terms.iter_mut().zip(claims) {
            term.row_claim = claim;
        }
    }
}

impl<'a, F, EF, R> BusCompositionProver<'a, F, EF, R>
where
    F: Field,
    EF: ExtensionField<F>,
    R: Field + Algebra<F>,
{
    /// Build the formal polynomial whose cube sum must equal the ProductGKR claims.
    ///
    /// # Arguments
    ///
    /// - `num_variables`: width of the shared cube, at least the tallest bus table.
    /// - `periodic`: the period vectors [`BusContext::period_vectors`] returns.
    /// - `to_repr`, `from_repr`: mutually inverse field isomorphisms between the challenge
    ///   field and the representation field, agreeing on the trace field.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        context: &'a BusContext<F, EF>,
        output: &BusReductionOutput<EF>,
        tables: &[&'a Table<F>],
        preprocessed: &[Option<&'a Table<F>>],
        periodic: &[Option<Vec<Vec<F>>>],
        public_values: &[&[F]],
        direction_challenge: EF,
        num_variables: usize,
        to_repr: fn(EF) -> R,
        from_repr: fn(R) -> EF,
        device: Option<&dyn BusFamilyDevice<F, EF>>,
    ) -> Self {
        debug_assert!(num_variables >= context.max_num_variables());
        // Sources, public values and plan constants enter `R` through its own embedding of `F`.
        debug_assert!(
            R::from(F::GENERATOR) == to_repr(EF::from(F::GENERATOR))
                && from_repr(to_repr(EF::GENERATOR)) == EF::GENERATOR,
            "the representation field must embed the trace field through the challenge field"
        );
        let weights: Vec<R> = output
            .challenges
            .fingerprint_weights()
            .into_iter()
            .map(to_repr)
            .collect();
        let offset = to_repr(output.challenges.offset);
        let mut airs = (0..tables.len()).map(|_| None).collect::<Vec<_>>();
        let mut row_points = (0..tables.len()).map(|_| Vec::new()).collect::<Vec<Vec<EF>>>();

        for direction in BusDirection::ALL {
            let direction_weight = match direction {
                BusDirection::Push => EF::ONE,
                BusDirection::Pull => direction_challenge,
            };
            for share in context.plan().terminal_shares(direction) {
                let air = share.owner.air;
                let row_point = &output.product.point[share.prefix_variables..];
                row_points[air] = row_point.to_vec();
                let block_weight = share
                    .prefix_weight(&output.product.point)
                    .expect("a planned share addresses its own product-tree point");
                let coefficient = to_repr(direction_weight * block_weight);
                let state = airs[air].get_or_insert_with(|| {
                    // Column views read a packed Boolean table without expanding it first.
                    // Only the columns a declaration reads are kept, and they are read in place.
                    // A device reads the columns where it holds them, so the host keeps none.
                    let main_columns = context.main_columns(air);
                    let table = tables[air];
                    let main = if device.is_some() {
                        Vec::new()
                    } else {
                        main_columns
                            .iter()
                            .map(|&column| Source::Committed(table.column(column)))
                            .collect::<Vec<_>>()
                    };
                    let fixed_columns = context.preprocessed_columns(air);
                    let fixed_width = preprocessed[air].map_or(0, Table::num_polys);
                    let preprocessed = preprocessed[air]
                        .iter()
                        .flat_map(|&table| {
                            fixed_columns
                                .iter()
                                .map(move |&column| Source::Committed(table.column(column)))
                        })
                        .collect::<Vec<_>>();
                    // Periodic columns keep one period each and fold exactly like committed ones.
                    let periodic_columns = context.periodic_columns(air);
                    let periodic_width = periodic[air].as_ref().map_or(0, Vec::len);
                    let height = 1usize << table.num_variables();
                    let periodic = periodic[air]
                        .iter()
                        .flat_map(|periods| {
                            periodic_columns
                                .iter()
                                .map(move |&column| Source::Periodic {
                                    period: periods[column].clone(),
                                    height,
                                })
                        })
                        .collect::<Vec<_>>();
                    AirState {
                        main,
                        main_layout: (main_columns.to_vec(), tables[air].num_polys()),
                        preprocessed,
                        preprocessed_layout: (fixed_columns.to_vec(), fixed_width),
                        periodic,
                        periodic_layout: (periodic_columns.to_vec(), periodic_width),
                        // No row variable is bound yet, so both prefix products are empty.
                        boundary: BoundaryEvals::at(&[]),
                        // A device holds its own equality weights; the host builds none.
                        equality: if device.is_some() {
                            Poly::new(vec![R::ONE])
                        } else {
                            Poly::new(
                                Point::new(
                                    row_point.iter().copied().map(to_repr).collect::<Vec<_>>(),
                                )
                                .equality_weights_msb(),
                            )
                        },
                        terms: Vec::new(),
                        projected: None,
                        packed_folds: None,
                        unused_prefix: num_variables - share.row_variables,
                        prefix_evaluation: R::ONE,
                        public_values: public_values[air].to_vec(),
                    }
                });
                // Row geometry is captured from the first share and reused by every later one.
                debug_assert_eq!(
                    state.unused_prefix,
                    num_variables - share.row_variables,
                    "every block of one AIR shares its trace height"
                );
                state.terms.push(CompositionTerm {
                    owner: share.owner,
                    bus: share.bus,
                    coefficient,
                    row_claim: R::ZERO,
                });
            }
        }

        let mut device_terms = Vec::new();
        for (index, air) in airs.iter_mut().enumerate() {
            let Some(air) = air else {
                continue;
            };
            if let Some(device) = device {
                device_terms.push(Some(air.device_terms(
                    device,
                    context,
                    output,
                    index,
                    tables[index].num_variables(),
                    &row_points[index],
                    to_repr,
                    from_repr,
                )));
                continue;
            }
            device_terms.push(None);
            // A dormant wide table benefits before its first active round: its initial
            // row claim reads the compact projection instead of revisiting every source.
            air.initialize_projection(context, &weights, offset);
            // A full-height table never reads its own initial row claim.
            if air.unused_prefix > 0 {
                air.initialize_claims(context, &weights, offset);
            }
        }

        Self {
            context,
            fingerprint_weights: weights,
            offset,
            equality_point: if airs.iter().flatten().any(|air| air.projected.is_some()) {
                output.product.point.iter().copied().map(to_repr).collect()
            } else {
                Vec::new()
            },
            airs: airs.into_iter().flatten().collect(),
            device_terms,
            degree: context.composition_degree(),
            round: 0,
            to_repr,
            from_repr,
        }
    }

    fn evaluate_air(&self, air: &AirState<'_, F, R>, node: R) -> R {
        debug_assert!(air.projected.is_none());
        let half = air.equality.as_slice().len() / 2;
        let packed_folds = air.packed_folds.as_ref();
        // Slot placement is settled once per term, outside the row loop below.
        let factors = air
            .terms
            .iter()
            .map(|term| {
                self.context
                    .plan()
                    .compile_factor(
                        term.bus,
                        self.context.interaction(term.owner),
                        &self.fingerprint_weights,
                        self.offset,
                    )
                    .expect("a checked bus plan compiles against its own declarations")
            })
            .collect::<Vec<_>>();

        // Interpolate shared columns once, then evaluate every declaration owned by this AIR.
        // The selectors' line at `node` is the selectors with `node` bound as one more variable.
        let mut prefix = air.boundary;
        prefix.apply(node);
        (0..half)
            .into_par_iter()
            .map_init(
                || {
                    (
                        R::zero_vec(air.main_layout.1),
                        R::zero_vec(air.preprocessed_layout.1),
                        R::zero_vec(air.periodic_layout.1),
                        Vec::new(),
                    )
                },
                |(main, prep, periodic, scratch), row| {
                    // Unread columns keep their zero, which no planned expression names.
                    for (&index, source) in air.main_layout.0.iter().zip(&air.main) {
                        main[index] = source.interpolate(row, half, node, packed_folds);
                    }
                    for (&index, source) in air.preprocessed_layout.0.iter().zip(&air.preprocessed)
                    {
                        prep[index] = source.interpolate(row, half, node, packed_folds);
                    }
                    for (&index, source) in air.periodic_layout.0.iter().zip(&air.periodic) {
                        periodic[index] = source.interpolate(row, half, node, packed_folds);
                    }
                    let boundary = BoundaryEvals::from_row_with_prefix(row, half, prefix);
                    let evaluation = BusEvaluation {
                        main,
                        preprocessed: prep,
                        public: &air.public_values,
                        periodic,
                        is_first_row: boundary.first,
                        is_last_row: boundary.last,
                        is_transition: boundary.transition,
                    };
                    let values = air.equality.as_slice();
                    let equality = values[row] + (values[row + half] - values[row]) * node;
                    air.terms
                        .iter()
                        .zip(&factors)
                        .map(|(term, factor)| {
                            let value = factor
                                .evaluate::<R>(scratch, evaluation)
                                .expect("a planned expression resolves against its folded table");
                            term.coefficient * equality * (value - R::ONE)
                        })
                        .sum::<R>()
                },
            )
            .sum()
    }
}

impl<F, EF, R> RoundProver<EF> for BusCompositionProver<'_, F, EF, R>
where
    F: Field,
    EF: ExtensionField<F>,
    R: Field + Algebra<F>,
{
    fn fold(&mut self, challenge: EF) {
        let challenge = (self.to_repr)(challenge);
        // Dormant blocks evaluate one more coordinate of χ_k at the all-one vertex.
        for (air, device) in self.airs.iter_mut().zip(&mut self.device_terms) {
            if self.round < air.unused_prefix {
                air.prefix_evaluation *= challenge;
                continue;
            }
            if let Some(device) = device {
                device.fold((self.from_repr)(challenge));
            } else if let Some(projected) = &mut air.projected {
                for projection in &mut projected.groups {
                    projection.fold(challenge);
                }
                let anchor =
                    self.equality_point[self.equality_point.len() - air.equality.num_variables()];
                projected.equality_prefix *= Point::eval_eq(&[anchor], &[challenge]);
                // Keep the suffix normalized even when the accumulated prefix becomes zero.
                air.equality.sum_prefix_var_mut();
            } else {
                air.fold_sources(challenge, self.round == air.unused_prefix);
            }
        }
        self.round += 1;
    }

    fn round_poly(&self) -> Vec<EF> {
        // Every projected body has degree at most two. Read its rows once for all
        // transmitted nodes, including when another AIR raises the shared degree.
        let projected = self
            .airs
            .iter()
            .map(|air| {
                if self.round < air.unused_prefix {
                    None
                } else {
                    air.projected
                        .as_ref()
                        .map(|projection| projection.round_coefficients(&air.equality))
                }
            })
            .collect::<Vec<_>>();
        // Generic-degree encoding omits node one, which the verifier derives from the claim.
        let nodes = (0..self.degree)
            .map(RoundPolyInterpolator::<EF>::transmitted_node)
            .collect::<Vec<_>>();
        // A device evaluates every node of the round in one pass.
        let device_bodies = self
            .airs
            .iter()
            .zip(&self.device_terms)
            .map(|(air, device)| {
                device
                    .as_ref()
                    .filter(|_| self.round >= air.unused_prefix)
                    .map(|device| device.round(&nodes))
            })
            .collect::<Vec<_>>();
        nodes
            .iter()
            .enumerate()
            .map(|(at, &node)| {
                let node = (self.to_repr)(node);
                let sum = self
                    .airs
                    .iter()
                    .zip(&projected)
                    .zip(&device_bodies)
                    .map(|((air, coefficients), device_body)| {
                        let body = if self.round < air.unused_prefix {
                            // χ_k contributes the current node; its remaining cube sum is one.
                            node * air.projected.as_ref().map_or_else(
                                || {
                                    air.terms
                                        .iter()
                                        .map(|term| term.coefficient * term.row_claim)
                                        .sum::<R>()
                                },
                                |projected| projected.row_claim,
                            )
                        } else if let Some(bodies) = device_body {
                            (self.to_repr)(bodies[at])
                        } else if let Some([constant, linear, quadratic]) = *coefficients {
                            let projection = air.projected.as_ref().unwrap();
                            let anchor = self.equality_point
                                [self.equality_point.len() - air.equality.num_variables()];
                            let equality =
                                projection.equality_prefix * Point::eval_eq(&[anchor], &[node]);
                            equality * (constant + node * (linear + node * quadratic))
                        } else {
                            // Active terms share one interpolation of their AIR columns.
                            self.evaluate_air(air, node)
                        };
                        air.prefix_evaluation * body
                    })
                    .sum();
                (self.from_repr)(sum)
            })
            .collect()
    }
}

#[cfg(test)]
#[path = "composition_projection_tests.rs"]
mod projection_tests;

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use p3_air::symbolic::AirLayout;
    use p3_air::{Air, BaseAir, WindowAccess};
    use p3_baby_bear::BabyBear;
    use p3_binary_field::{BinaryField128, Ghash128};
    use p3_bus::{BusActivation, BusDirection, BusInteractionBuilder, BusName, BusSymbolicBuilder};
    use p3_field::extension::BinomialExtensionField;
    use p3_field::{Algebra, Field, PrimeCharacteristicRing};
    use p3_matrix::dense::RowMajorMatrix;
    use p3_multilinear_util::poly::Poly;
    use p3_sumcheck::generic_degree::RoundPolyInterpolator;
    use p3_sumcheck::layout::{ColumnView, Table};
    use p3_util::log2_strict_usize;
    use rand::distr::{Distribution, StandardUniform};
    use rand::rngs::SmallRng;
    use rand::{RngExt, SeedableRng};

    use super::{PackedColumnFolds, Source};
    use crate::selectors::BoundaryEvals;

    struct TransitionBusAir;

    impl BaseAir<BabyBear> for TransitionBusAir {
        fn width(&self) -> usize {
            // One column supplies the payload used by the transition-weighted tuple.
            1
        }
    }

    impl<AB: BusInteractionBuilder<F = BabyBear>> Air<AB> for TransitionBusAir {
        fn eval(&self, builder: &mut AB) {
            // Multiplying by the transition selector exposes its round-degree contribution.
            let value: AB::Expr = builder.main().current_slice()[0].into();
            builder.push_bus_interaction(
                BusName::new("transition"),
                BusDirection::Push,
                [builder.is_transition() * value],
                BusActivation::Always,
            );
        }
    }

    #[test]
    fn transition_selectors_contribute_one_to_each_round_degree() {
        let profile: BusSymbolicBuilder<BabyBear> =
            BusSymbolicBuilder::from_air(&TransitionBusAir, AirLayout::from_air(&TransitionBusAir));

        assert_eq!(
            profile.interactions()[0].factor_degree_multiple_with_transition(1),
            2
        );
    }

    #[test]
    fn round_nodes_are_distinct_in_characteristic_two() {
        // Integer embedding would map node two back to zero in characteristic two.
        let nodes = (0..5)
            .map(RoundPolyInterpolator::<BinaryField128>::transmitted_node)
            .collect::<alloc::vec::Vec<_>>();

        assert_eq!(nodes[0], BinaryField128::ZERO);
        assert_ne!(nodes[1], BinaryField128::ZERO);
        for (index, node) in nodes.iter().enumerate() {
            assert!(!nodes[index + 1..].contains(node));
        }
    }

    /// Runs one source through every round beside the dense polynomial it stands for.
    ///
    /// Each round checks the line the prover evaluates at a node, then the fold it keeps.
    /// The closed-form selectors are checked the same way against materialized indicators.
    fn assert_folds_like_dense<F, EF>(
        mut source: Source<'_, F, EF>,
        cells: &[F],
        rng: &mut SmallRng,
    ) where
        F: Field,
        EF: Field + Algebra<F>,
        StandardUniform: Distribution<EF>,
    {
        let height = cells.len();
        let mut packed_folds = matches!(source, Source::Committed(ColumnView::Boolean { .. }))
            .then(PackedColumnFolds::new);
        // The line through rows `row` and `row + half` of a dense polynomial, at `node`.
        let line = |poly: &Poly<EF>, row: usize, node: EF| {
            let values = poly.as_slice();
            let half = values.len() / 2;
            values[row] + (values[row + half] - values[row]) * node
        };
        let selectors =
            |boundary: BoundaryEvals<EF>| [boundary.first, boundary.last, boundary.transition];
        let mut dense = Poly::new(cells.iter().map(|&cell| EF::from(cell)).collect());
        let mut prefix = BoundaryEvals::<EF>::at(&[]);
        let mut indicators = [
            Poly::new((0..height).map(|row| EF::from_bool(row == 0)).collect()),
            Poly::new(
                (0..height)
                    .map(|row| EF::from_bool(row + 1 == height))
                    .collect(),
            ),
            Poly::new(
                (0..height)
                    .map(|row| EF::from_bool(row + 1 < height))
                    .collect(),
            ),
        ];

        // A dormant table's claim reads every row before any fold.
        for row in 0..height {
            assert_eq!(source.at(row), dense.as_slice()[row]);
            assert_eq!(
                selectors(BoundaryEvals::from_row(row, height)),
                indicators.each_ref().map(|poly| poly.as_slice()[row])
            );
        }

        for round in 0..log2_strict_usize(height) {
            let half = height >> (round + 1);
            let active_folds = packed_folds.as_ref().filter(|_| round > 0);
            for node in [EF::ZERO, EF::ONE, EF::interpolation_node(2), rng.random()] {
                let mut at_node = prefix;
                at_node.apply(node);
                for row in 0..half {
                    assert_eq!(
                        source.interpolate(row, half, node, active_folds),
                        line(&dense, row, node)
                    );
                    assert_eq!(
                        selectors(BoundaryEvals::from_row_with_prefix(row, half, at_node)),
                        indicators.each_ref().map(|poly| line(poly, row, node))
                    );
                }
            }

            let challenge: EF = rng.random();
            if let Some(folds) = &mut packed_folds {
                folds.bind(challenge);
            }
            source.fold(challenge, packed_folds.as_ref());
            dense.fix_prefix_var_mut(challenge);
            prefix.apply(challenge);
            for poly in &mut indicators {
                poly.fix_prefix_var_mut(challenge);
            }
            if let Some(folds) = packed_folds.as_ref().filter(|folds| !folds.materializes()) {
                let Source::Committed(column @ ColumnView::Boolean { .. }) = &source else {
                    panic!("early packed folds do not materialize the column");
                };
                for row in 0..half {
                    assert_eq!(folds.value(*column, row), dense.as_slice()[row]);
                }
            } else {
                let Source::Folded(folded) = &source else {
                    panic!("a materialized column lives in the representation field");
                };
                assert_eq!(folded.as_slice(), dense.as_slice());
                packed_folds = None;
            }
        }
    }

    /// Dense, Boolean-packed and periodic columns of every height up to two packed words.
    fn assert_sources_fold_like_dense<F, EF>(rng: &mut SmallRng)
    where
        F: Field,
        EF: Field + Algebra<F>,
        StandardUniform: Distribution<F> + Distribution<EF>,
    {
        for log_height in 0..=7 {
            let height = 1usize << log_height;

            // Two columns, so the one under test starts at a nonzero offset.
            let cells: Vec<F> = (0..2 * height).map(|_| rng.random()).collect();
            let dense = Table::new(RowMajorMatrix::new(cells.clone(), height));
            let source = Source::Committed(dense.column(1));
            assert_folds_like_dense::<F, EF>(source, &cells[height..], rng);

            // Three Boolean columns, 64 rows to a word, with bit zero holding the first row.
            let bits: Vec<[bool; 3]> = (0..height)
                .map(|_| [rng.random(), rng.random(), rng.random()])
                .collect();
            let mut words = vec![0u64; 3 * height.div_ceil(64)];
            for (row, row_bits) in bits.iter().enumerate() {
                for (column, &bit) in row_bits.iter().enumerate() {
                    words[(row / 64) * 3 + column] |= u64::from(bit) << (row % 64);
                }
            }
            let packed = Table::from_packed_bits(RowMajorMatrix::new(words, 3), log_height);
            let cells: Vec<F> = bits.iter().map(|row| F::from_bool(row[1])).collect();
            assert_folds_like_dense::<F, EF>(Source::Committed(packed.column(1)), &cells, rng);

            // Every period that divides the height, from a constant up to the whole column.
            for log_period in 0..=log_height {
                let period: Vec<F> = (0..1 << log_period).map(|_| rng.random()).collect();
                let cells: Vec<F> = (0..height).map(|row| period[row % period.len()]).collect();
                let source = Source::Periodic { period, height };
                assert_folds_like_dense::<F, EF>(source, &cells, rng);
            }
        }
    }

    #[test]
    fn sources_fold_like_dense_polynomials() {
        // The prover reads table columns and period vectors in place.
        // It keeps the selectors in closed form.
        // Any value differing from the dense challenge-field polynomials would change the proof.
        let mut rng = SmallRng::seed_from_u64(0xB05);
        assert_sources_fold_like_dense::<BinaryField128, BinaryField128>(&mut rng);
        assert_sources_fold_like_dense::<BabyBear, BinomialExtensionField<BabyBear, 4>>(&mut rng);
        // A representation backend keeps the same sources in another basis of the challenge field.
        assert_sources_fold_like_dense::<BinaryField128, Ghash128>(&mut rng);
    }
}
