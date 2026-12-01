# Playbook: field family selection

The schema holds a role and a family for every field. `propose_schema` fills in
defaults with a reason; you check them against the profile and change them with
`update_schema`. No field is one-hot encoded anywhere in dmx: every role has
its own family. The full routing map is
[`model-routing.md`](../../dmx-local-modeling/references/model-routing.md), and
the rules are in `harness/knowledge/role_families.json` (RF-NN, each citing its
source).

## Roles and their families

The first family listed is the default. Candidate families come from the
schema, not from this table, so read `candidates` in the `propose_schema` result.

| Role | Families | Choose by |
|---|---|---|
| `continuous` | Gaussian | Roughly symmetric real values. |
| `positive_continuous` | LogGaussian, Gamma, Exponential | LogGaussian for log-normal-looking data, Gamma for skewed positive data, Exponential for a strong right tail with a memoryless assumption. |
| `count` | Poisson, Geometric, IntegerCategorical, Binomial | Poisson for rate-like events; Geometric for counts until first success (values at least 1); Binomial for a bounded number of successes; IntegerCategorical for a few integer codes. |
| `binary` | Categorical, Binomial | Use Categorical unless there is a reason to do otherwise. |
| `categorical` | Categorical, IntegerCategorical | Categorical for labels; IntegerCategorical when the values are integer codes. |
| `text_bag` | Multinomial, IntegerMultinomial | Count-vector or bag-of-words values. |
| `text_sequence` | Sequence, MarkovChain | Sequence when items are conditionally independent; MarkovChain when order matters. |
| `set` | BernoulliSet, IntegerBernoulliSet | Unordered membership. |
| `sequence` | MarkovChain, Sequence, HiddenMarkovModel, IntegerHiddenMarkovModel | Ordered sequences. MarkovChain when order matters; Sequence when items are conditionally independent. |
| `datetime` | Gaussian, IntegerCategorical, Categorical | No dedicated time family. Say which numeric or categorical stand-in you chose. |
| `label` | Categorical, IntegerCategorical | A known label modeled like a categorical field. |
| `id`, `group_key`, `ignored` | Ignored | Not modeled. `id` can also be switched to Categorical, which you should rarely do. |

## Checks before you accept a default

1. **Identifiers.** A field with a distinct count near the row count is an `id`.
   Keep it ignored. It is also protected by the privacy filter.
2. **High-cardinality strings.** If a "categorical" has hundreds of values,
   either ignore it or re-role it. Categories that appear only in the held-out
   rows make the held-out score infinite-negative, so the default split fails.
3. **Positive data.** LogGaussian, Gamma, and Exponential need values above 0.
   If the minimum in the profile is 0 or negative, keep Gaussian or change the
   data upstream.
4. **Counts.** Geometric needs values of at least 1. Poisson assumes mean about
   equal to variance; if the profile shows a variance far above the mean, say
   that the Poisson fit will be crude.
5. **Missing values.** Mark the field `optional` when missingness is
   structural. It is wrapped so missing rows are modeled, not dropped. If the
   missing rate is high because of a data problem, say so instead.
6. **Sensitive fields.** Flag them with `sensitive: true` first.
7. **Datetime and group keys.** A `datetime` has only stand-in families, and a
   `group_key` is ignored by the tools, so group structure is not modeled (see
   [`playbook-keys.md`](playbook-keys.md)). Say what is missing instead of
   forcing a family.

## After a fit

If one field fits far worse than the rest, try another family for that field
(DM-01, proposed; per-field held-out scores are not a tool output yet, so
compare two `fit_model` runs that differ in only that field's family).
