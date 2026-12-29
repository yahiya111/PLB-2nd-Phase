# Integrated Research Plan

## 1. Overall Research Goal

The project will develop a scientifically defensible framework for generating realistic synthetic 144-hour environmental trajectories for Potato Late Blight (PLB), deriving Leaf Wetness Duration (LWD), estimating epidemiological PLB risk, validating the synthetic trajectories statistically and epidemiologically, and later extending the framework toward multimodal image–environment modeling.

The project will deliberately distinguish between:

1. observed environmental data,
2. synthetic environmental trajectories,
3. epidemiologically derived risk,
4. independently sourced disease images, and
5. future synthetic disease-progression image sequences.

The central principle is that, when image-level environmental metadata are unavailable, an image must never be presented as having actually occurred under a particular generated weather trajectory. Instead, the relationship will be formulated as a probabilistic and epidemiologically constrained synthetic association. The current project architecture already separates the environmental module from the later image module for this reason.

---

# 2. Core Research Architecture

The complete long-term architecture will be:

**Real Weather Data**  
↓  
**Weather Preprocessing and Quality Control**  
↓  
**Multivariate Temporal Weather Generator**  
↓  
**Synthetic 144-hour Environmental Trajectories**  
↓  
**LWD Derivation**  
↓  
**PLB Epidemiological Risk Estimation**  
↓  
**Statistical + Epidemiological Validation**  
↓  
**Environmental Risk Representation**  
↓  
**Probabilistic Image–Environment Association**

Then, as a future extension:

**Environmental Risk Trajectory**  
↓  
**Disease Progression Model**  
↓  
**Synthetic Disease-State Trajectory**  
↓  
**Synthetic Image Sequence**

Therefore, the long-term conceptual chain becomes:

**Weather → LWD → PLB Risk → Disease Progression → Image**

while independently sourced real images can be connected through a separate probabilistic association layer.

---

# 3. Phase I — Literature Evidence Extraction

## Step 1. Extract methodology-relevant evidence from the 14 selected papers

The first task is not to search for many additional papers. The current literature set should be systematically analyzed.

For each paper, extract:

- research objective
- data source
- geographical context
- environmental variables
- temporal resolution
- modeling method
- assumptions
- thresholds or mathematical formulations
- rainfall treatment
- LWD treatment
- dependency modeling
- validation procedure
- quantitative findings
- strengths
- limitations
- exact relevance to our methodology
- what methodological decision the paper supports
- what methodological decision the paper does not support

This follows the current research framework directly.

### Output

A structured evidence matrix for all 14 papers.

---

# 4. Phase II — Finalize the Environmental Variables

## Step 2. Establish the core environmental variables

The current candidate set is:

**Temperature (T)**  
**Relative Humidity (RH)**  
**Rainfall (Rain)**  
**Leaf Wetness Duration (LWD)**

The role of soil moisture (SM) must remain an evidence-based decision rather than an assumption.

Therefore:

**T + RH + Rain → current core candidate**

**SM → conditional variable**

The final decision must come from the evidence in the selected PLB and soil-moisture literature.

### Output

A formal variable-selection justification suitable for the methodology section.

---

# 5. Phase III — Finalize the LWD Formulation

## Step 3. Compare the candidate LWD methods

The candidate formulations should be compared systematically.

### Candidate A — Simple empirical/threshold approach

Use combinations of:

- RH
- temperature
- rainfall
- humidity/wetness thresholds

Advantages:

- simple
- interpretable
- fast
- easy to apply to 144-hour synthetic trajectories

### Candidate B — Lightweight empirical/ML approach

Use meteorological and temporal variables to estimate LWD.

Advantages:

- potentially better predictive flexibility
- can model nonlinear relationships

Risks:

- greater model complexity
- stronger dependence on training data
- less direct interpretability

### Candidate C — Simplified mechanistic approach

Represent wetness formation, persistence and drying using a simplified physical formulation.

Advantages:

- physically interpretable
- potentially more scientifically defensible

Risks:

- more required inputs
- greater parameterization complexity

The final method will be selected using:

**simplicity + interpretability + hourly compatibility + computational practicality + literature support.**

The project should not select the final LWD formulation before the relevant evidence from Papers 6–8 is extracted.

### Output

One finalized LWD formulation and a clear justification for why it was selected over the alternatives.

---

# 6. Phase IV — Finalize the Real-Weather Data Strategy

## Step 4. Establish the reference weather dataset

The planned hierarchy is:

### Primary

**ERA5-Land**

### Secondary

**NASA POWER**

### Observational validation

**BMD / local field station / university / research-partner observations**

The main geographical context will initially remain:

**Gobindaganj/Sapmara, Gaibandha, Bangladesh**

rather than unnecessarily expanding to many regions before the core methodology is stable.

### Output

A documented data-source strategy explaining:

- why the primary source was selected
- what the secondary source is used for
- how local observations will be used if obtainable
- the limitations of each source

---

# 7. Phase V — Build the Real-Weather Preprocessing Pipeline

## Step 5. Collect and harmonize the environmental data

Before model development, construct a reproducible preprocessing pipeline covering:

1. timezone handling
2. hourly temporal alignment
3. missing-value treatment
4. variable-name harmonization
5. unit conversion
6. rainfall normalization
7. impossible-value detection
8. outlier and quality checks
9. consistency checking between variables
10. train/validation/test temporal splitting where appropriate

The preprocessing pipeline should be identical or explicitly transformed when applied to different weather sources.

### Output

A clean hourly environmental dataset ready for model development.

---

# 8. Phase VI — Select the Weather-Generator Method

## Step 6. Compare candidate generator families

The candidate families are:

### A. Conditional transition / Markov-type model

### B. Multivariate statistical weather generator

### C. Copula-based dependency model

### D. Another lightweight probabilistic/statistical framework supported by the literature

No method should be selected merely because it is mathematically sophisticated.

The comparison criteria are:

- temporal dependence
- persistence
- cross-variable dependence
- rainfall structure
- hourly/diurnal behavior
- ability to generate consecutive 144-hour trajectories
- interpretability
- implementation complexity
- literature support

The current methodology explicitly rejects selecting a method such as copula, Markov or GLM automatically before evidence extraction.

### Output

One selected weather-generator architecture with a documented justification.

---

# 9. Phase VII — Explicitly Model Rainfall Structure

## Step 7. Separate rainfall occurrence and intensity

Because rainfall is zero-heavy, skewed and potentially heavy-tailed, the generator should conceptually distinguish:

**Rain occurrence**

from

**Rain intensity conditional on occurrence**

Therefore:

\[
Rain_t =
\begin{cases}
0, & \text{dry state}\\
X_t, & \text{wet state}
\end{cases}
\]

The exact statistical implementation will be selected from the evidence rather than imposed in advance.

This is important because realistic rainfall behavior directly affects:

- wetness
- LWD
- PLB risk
- wet/dry spell structure.

The project baseline already identifies rainfall occurrence + intensity as an important methodological issue.

### Output

A rainfall component capable of reproducing realistic dry periods, wet periods, rainfall amounts and extremes.

---

# 10. Phase VIII — Generate Synthetic 144-hour Environmental Trajectories

## Step 8. Generate consecutive trajectories

The central generated object will be:

\[
E_{1:144}
=
\{T_t,RH_t,Rain_t,(SM_t)\}_{t=1}^{144}
\]

The trajectories must represent realistic consecutive hourly weather states.

They should NOT be generated as:

\[
X_1,X_2,\ldots,X_{144}
\]

where each hour is sampled independently.

Instead, the generator should explicitly preserve:

- temporal correlation
- persistence
- hourly structure
- diurnal behavior
- rainfall event structure
- cross-variable dependence.

This follows the project requirement to preserve temporal and cross-variable properties rather than generating independent hourly samples.

### Output

A large collection of synthetic 144-hour environmental trajectories.

---

# 11. Phase IX — Derive LWD From Every Synthetic Trajectory

## Step 9. Convert environmental trajectories into wetness trajectories

For every generated trajectory:

\[
T_{1:144},RH_{1:144},Rain_{1:144}
\]

will be passed through the selected LWD formulation.

The output will be:

\[
LWD_{1:144}
\]

or an equivalent hourly wetness-state representation from which LWD duration can be calculated.

This means the generated LWD should be a consequence of the synthetic environment rather than an independently sampled variable.

### Important principle

We should not generate:

\[
T,\ RH,\ Rain,\ LWD
\]

independently.

Instead:

\[
T,\ RH,\ Rain
\rightarrow
LWD
\]

This maintains causal/modeling consistency inside the environmental module.

---

# 12. Phase X — Calculate Time-Varying PLB Risk

## Step 10. Transform environmental exposure into epidemiological risk

For every trajectory:

\[
E_{1:144}
\rightarrow
LWD_{1:144}
\rightarrow
R_{1:144}
\]

where:

\[
R_t = f(T_t,RH_t,Rain_t,LWD_t,\ldots)
\]

according to the selected epidemiologically defensible PLB formulation.

The important point is that we should retain the **entire risk trajectory**, not merely one final risk value.

For example:

\[
R_1,R_2,\ldots,R_{144}
\]

This will later allow the system to support disease-progression modeling.

### Additional derived descriptors

Each trajectory can also store:

- cumulative risk
- number of conducive hours
- duration of favourable periods
- wet-spell characteristics
- dry-spell characteristics
- rainfall-event characteristics
- maximum risk
- persistence of favourable conditions

### Output

A trajectory-level epidemiological representation.

---

# 13. Phase XI — Statistical Validation of the Weather Generator

## Step 11. Validate synthetic weather against reference weather

Validation will occur at several levels.

### A. Marginal realism

Compare:

- T
- RH
- Rain
- LWD

using:

- distributions
- empirical CDFs
- quantiles
- mean
- variance
- extremes.

### B. Temporal realism

Evaluate:

- ACF
- lag dependence
- persistence
- wet/dry spells
- sequential patterns.

### C. Cross-variable realism

Evaluate:

- T–RH
- Rain–RH
- Rain–T
- any additional retained dependencies.

### D. Diurnal/seasonal realism

Evaluate:

- hour-of-day structure
- day/night patterns
- relevant seasonal structure.

### E. Rainfall-event realism

Evaluate:

- zero-rain proportion
- occurrence frequency
- intensity distribution
- wet spells
- dry spells
- heavy-rain events.

### F. LWD realism

Compare generated LWD with available observed/reference LWD or literature-supported behavior where direct measurements are unavailable.

The current plan explicitly requires both statistical and epidemiological validation rather than only checking marginal distributions.

---

# 14. Phase XII — Epidemiological Validation

## Step 12. Validate the Weather → LWD → PLB Risk chain

This is separate from ordinary weather-generation validation.

The question is:

> Do realistic synthetic weather trajectories produce realistic epidemiological behavior?

Therefore evaluate:

\[
Weather
\rightarrow
LWD
\rightarrow
PLB\ Risk
\]

against:

- documented PLB rules/models
- known favourable environmental regimes
- available field observations where possible
- literature-supported disease-development behavior.

The objective is not merely to show that the synthetic weather “looks real.”

The objective is to show that the environmental trajectories also produce **epidemiologically plausible PLB risk patterns**.

---

# 15. Phase XIII — Freeze the Environmental Module

## Step 13. Establish a stable environmental simulation engine

Only after the previous validation stages succeed should the environmental module be considered stable.

The stable module will take:

**reference-data configuration**

and produce:

\[
144h\ Weather
\rightarrow
LWD
\rightarrow
PLB\ Risk
\]

with all intermediate outputs retained.

This becomes the foundation for all later multimodal experiments.

---

# 16. Phase XIV — Independent Image Module

## Step 14. Process disease images separately

Initially, image datasets such as PlantVillage and PlantSeg remain independent from environmental data.

The image module will produce a visual representation such as:

\[
Image
\rightarrow
Disease\ Class / Severity / Lesion\ Representation
\]

No image should be assigned a specific real weather history unless actual metadata exist.

The project baseline explicitly identifies this separation because these image datasets cannot automatically be treated as image-level weather-labeled datasets.

### Output

An image-derived disease phenotype representation.

---

# 17. Phase XV — Synthetic Probabilistic Image–Environment Pairing

## Step 15. Construct epidemiologically constrained synthetic associations

Under the assumption that image-level environmental metadata are unavailable, we will NOT create hard observed pairs.

Instead:

\[
Image_i
\rightarrow
S_i
\]

and

\[
Trajectory_j
\rightarrow
R_j
\]

Then construct:

\[
P(Trajectory_j\mid Image_i)
\]

using an explicitly defined compatibility mechanism informed by epidemiological risk.

Conceptually:

\[
P(E_j\mid I_i)
\propto
K(S_i,R_j)\,P(E_j)
\]

where:

- \(S_i\) = image phenotype
- \(R_j\) = epidemiological risk representation
- \(K\) = epidemiologically informed compatibility function
- \(P(E_j)\) = prior probability of the environmental trajectory

The resulting association must be labeled explicitly as:

**synthetic**

**probabilistic**

**epidemiologically constrained**

It must not be described as a true historical image-weather pair.

---

# 18. Phase XVI — Prevent Circular Validation

## Step 16. Keep pairing separate from biological validation

The synthetic pairing mechanism must never be used as proof of the same biological relationship that was built into the pairing rule.

For example:

**Do not do this:**

Image severity  
↓  
assign high PLB-risk weather  
↓  
observe strong severity–risk association  
↓  
claim the weather model has demonstrated the severity relationship.

That would be circular.

Instead:

- weather-generator validity is evaluated independently,
- epidemiological validity is evaluated independently,
- image-pairing behavior is treated as a synthetic modeling experiment.

The current research architecture already identifies circular methodology as a specific danger to avoid.

---

# 19. Phase XVII — Add the Future Disease-Progression Layer

## Step 17. Introduce a latent disease-state trajectory

After the environmental module and initial image-association module are stable, introduce:

\[
R_{1:144}
\rightarrow
D_{1:144}
\]

where \(D_t\) represents a latent disease-development state such as:

- infection state
- lesion burden
- disease severity
- affected-area fraction.

A possible conceptual formulation is:

\[
D_t=f(D_{t-1},R_t)
\]

This creates temporal disease progression rather than isolated synthetic disease images.

---

# 20. Phase XVIII — Generate Synthetic Image Sequences

## Step 18. Convert disease progression into synthetic images

Once the latent progression model is established:

\[
D_t
\rightarrow
I_t
\]

giving:

\[
I_1,I_2,\ldots,I_{144}
\]

or selected time points such as:

\[
I_0,I_{24},I_{48},I_{72},I_{96},I_{120},I_{144}
\]

The conceptual long-term pipeline becomes:

\[
\boxed{
Weather
\rightarrow
LWD
\rightarrow
PLB\ Risk
\rightarrow
Disease\ Progression
\rightarrow
Synthetic\ Image\ Sequence
}
\]

This is a later extension, not a prerequisite for the initial environmental study.

---

# 21. Phase XIX — Validate Synthetic Disease Progression

## Step 19. Validate the synthetic image-development process independently

The synthetic image generator must be evaluated at several levels:

### Epidemiological consistency

Does increased cumulative/conducive exposure produce disease progression patterns consistent with the underlying disease model?

### Temporal consistency

Does disease progression behave smoothly and plausibly over time?

### Visual consistency

Do generated images remain visually compatible with the intended disease states?

### Distributional realism

Do generated disease appearances resemble the visual distributions of appropriate real image datasets?

### Independence from pairing assumptions

Does changing the image–environment pairing mechanism substantially alter the conclusions?

This last point can become a robustness analysis.

---

# 22. Phase XX — Sensitivity and Robustness Analysis

## Step 20. Test whether conclusions depend on one modeling assumption

The framework should eventually test alternative assumptions for:

- LWD formulation
- weather-generator configuration
- rainfall treatment
- epidemiological risk formulation
- image–environment compatibility function
- disease-progression model.

The objective is not to prove that one arbitrary model is “true.”

The objective is to determine whether the main findings remain reasonably stable across scientifically plausible alternatives.

This will substantially strengthen the eventual paper.

---

# 23. Data Provenance Rules

Every generated sample should retain explicit provenance.

For example:

**Trajectory ID**

**Source weather data**

**Generation method**

**Random seed / reproducibility information**

**Temporal configuration**

**LWD method**

**PLB-risk method**

**Image source**

**Pairing type**

**Metadata availability**

**Synthetic/observed flag**

This makes it impossible to accidentally present synthetic pairs as real observations.

---

# 24. Final Evidence and Claim Structure

The final research should distinguish four types of statements:

### Evidence from literature

What published studies directly establish.

### Web/data verified information

Current information about datasets, platforms or data availability.

### Methodological inference

What logically follows from the evidence but was not directly demonstrated by a paper.

### Our proposed framework

What we designed ourselves.

This distinction is already a core rule of the project.

---

# 25. Final Research Pipeline

The complete long-term framework can therefore be represented as:

```text
                    ┌──────────────────────┐
                    │ Literature Evidence  │
                    └──────────┬───────────┘
                               ↓
                    Variable Selection
                               ↓
                    LWD Method Selection
                               ↓
                    Weather Data Sources
                               ↓
                    Data Preprocessing
                               ↓
                ┌───────────────────────────┐
                │ Multivariate Weather      │
                │ Generator                 │
                └─────────────┬─────────────┘
                              ↓
                 Synthetic 144-h Weather
                              ↓
                     LWD Derivation
                              ↓
                  PLB Risk Trajectory
                              ↓
              ┌───────────────┴───────────────┐
              ↓                               ↓
     Statistical Validation          Epidemiological
                                      Validation
              │                               │
              └───────────────┬───────────────┘
                              ↓
                  Stable Environmental
                       Simulation
                              ↓
               ┌──────────────┴──────────────┐
               ↓                             ↓
        Real Disease Images          Synthetic Disease
                                     Progression Model
               ↓                             ↓
      Image Phenotype                 Synthetic Images
               └──────────────┬──────────────┘
                              ↓
            Probabilistic / Epidemiologically
                  Constrained Association
                              ↓
              Multimodal Experimental Framework
```

---

# 26. Recommended Execution Order

The practical order should be:

**Step 1:** Extract evidence from the 14 papers.

**Step 2:** Build the evidence matrix.

**Step 3:** Finalize T/RH/Rain and decide whether SM is required.

**Step 4:** Select and justify the LWD formulation.

**Step 5:** Finalize ERA5-Land/NASA POWER/local-observation strategy.

**Step 6:** Build preprocessing.

**Step 7:** Compare weather-generator candidates.

**Step 8:** Select and implement the generator.

**Step 9:** Generate 144-hour trajectories.

**Step 10:** Derive LWD.

**Step 11:** Derive PLB risk trajectories.

**Step 12:** Perform statistical validation.

**Step 13:** Perform epidemiological validation.

**Step 14:** Freeze the environmental module.

**Step 15:** Build the independent image phenotype module.

**Step 16:** Build synthetic probabilistic image–environment association.

**Step 17:** Perform sensitivity analysis for the pairing mechanism.

**Step 18:** Introduce the latent disease-progression model.

**Step 19:** Generate synthetic disease-progression image sequences.

**Step 20:** Validate the synthetic multimodal framework and document limitations.

---

# 27. Core Scientific Principle of the Project

The strongest overall methodological principle will be:

\[
\boxed{
\text{Generate realistic environment first}
}
\]

\[
\boxed{
\text{derive epidemiologically meaningful risk second}
}
\]

\[
\boxed{
\text{associate images probabilistically rather than fabricating metadata}
}
\]

and only then:

\[
\boxed{
\text{generate synthetic disease progression/images as a separate extension}
}
\]

This ensures that the project does not depend on nonexistent image metadata, does not fabricate historical weather-image correspondence, does not use synthetic pairing as biological proof, and preserves a clear distinction between observed data, epidemiological inference, and simulation. The separation between environmental generation and later image–environment linkage is also consistent with the current project architecture.

---

# 28. Immediate Next Action

The immediate task is therefore:

**Do not start final coding yet.**

First complete:

**14-paper evidence extraction → evidence matrix → variable decision → LWD decision → weather-generator decision.**

Only after these decisions are evidence-supported should the environmental implementation begin. This preserves the project's existing principle of selecting the simplest defensible methodology rather than introducing unnecessary complexity.