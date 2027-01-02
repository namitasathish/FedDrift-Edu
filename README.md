<p align="center">
  <img src="docs/images/header.svg" width="100%" alt="FedDrift-Edu: four paper boats, one per college, send signals to a lighthouse. When boat D drifts, its signal gets smaller">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/ICISCS_2026-Paper-FFD166?style=flat-square&labelColor=0B2440" alt="Paper at ICISCS 2026">
  <img src="https://img.shields.io/badge/Dataset-OULAD-4FC3C7?style=flat-square&labelColor=0B2440" alt="Dataset: OULAD">
  <img src="https://img.shields.io/badge/Learning-Federated-FF6B57?style=flat-square&labelColor=0B2440" alt="Federated learning">
</p>

<p align="center">
  <b>FedDrift-Edu helps colleges spot at-risk students together, without sharing student records, and keeps working as each term's data changes.</b><br>
  Paper at ICISCS 2026, IPEC Ghaziabad. Tested on the public OULAD dataset.
</p>

<p align="center">
  <a href="#what-it-does"><b>What&nbsp;it&nbsp;does</b></a>&nbsp;·
  <a href="#one-round-start-to-finish">One&nbsp;round</a>&nbsp;·
  <a href="#how-good-are-the-predictions">Results</a>&nbsp;·
  <a href="#graphs">Graphs</a>&nbsp;·
  <a href="#how-it-works">How&nbsp;it&nbsp;works</a>&nbsp;·
  <a href="#limits">Limits</a>&nbsp;·
  <a href="#find-out-more">Paper</a>
</p>

<p align="center">
  <img src="docs/images/divider.svg" width="100%" alt="">
</p>

## The problem

A model that flags at-risk students learns from one term's clicks, submissions and scores. The next
term, students behave differently, and the model gets worse without anyone noticing. That is
concept drift, and it means missed students and wasted faculty time.

Pooling records from several colleges to retrain is difficult, because India's Digital Personal
Data Protection (DPDP) Act 2023 limits how student data can be used. Federated learning keeps the
records at each college, but the standard method, FedAvg, trusts every college's update equally,
even one whose data has shifted.

FedDrift-Edu has each college measure its own drift, and gives the drifting ones less say in the
shared model.

## What it does

| | |
|---|---|
| **Local training** | Each institution trains on its own data. Raw records never leave |
| **Drift score** | A Page-Hinkley or ADWIN detector turns the model's recent errors into one number from 0 to 1 |
| **Drift-aware weighting** | The server gives a drifting institution less weight, but never drops it |
| **Explanation tracking** | SHAP values are compared every round to check that the model's reasons stay steady |
| **Audit log** | Every weighting decision is written to a JSON Lines file, with no student records in it |
| **Evaluation** | Four strategies, ten random seeds, significance tests and an ablation study |

## One round, start to finish

1. **Receive.** Each institution gets the current shared model.
2. **Check.** It runs the model on its own validation data, week by week, and the detector turns the
   errors into a drift score.
3. **Train.** It trains the model further on its own data.
4. **Send.** Only the model parameters, the drift score and a SHAP summary go to the server.
5. **Weight and combine.** The server weights each institution by `1 / (1 + drift score)`, scales
   the weights to add up to 1, and combines the models.
6. **Log.** One record per institution is added to the audit log, like this example from the paper:

```json
{"round": 8, "client_id": "client_D", "drift_score": 1.0,
 "detector_used": "PH", "weight_applied": 0.21,
 "val_f1_before": 0.62, "val_f1_after": 0.63,
 "explanation_drift": 0.0001, "timestamp_utc": "..."}
```

### How drift changes the weight

<p align="center">
  <img src="docs/images/drift-weight.svg" width="100%" alt="A paper boat slides down a curve. Drift 0 keeps full weight, 0.25 gives 80 percent, 0.5 gives 67, 0.75 gives 57 and 1 gives 50">
</p>

These are the weights before scaling. An institution with the highest drift score gets half the raw
weight of one with no drift.

## Why it matters

**For a college:** it can learn from other colleges' data without handing over its own.

**For faculty advisors:** the reasons behind an at-risk flag stay steady from round to round, so
they are easier to trust.

**For auditors:** the log shows what was decided, why, and whether it helped, without opening any
student data.

FedDrift-Edu does **not make a deployment DPDP compliant by itself**. Compliance also covers
consent, notice, retention and breach handling, and needs legal review. It has not been tested in
real institutions either.

## How good are the predictions?

Measured on students the model had never seen, over ten random seeds. The main test is
out-of-distribution (OOD): students from the later 2014 presentations. Results we did not like are
here too.

| Strategy (logistic regression) | OOD macro-F1 | In-distribution macro-F1 | OOD AUC |
|---|---|---|---|
| FedAvg | 0.664 ± 0.011 | 0.585 ± 0.027 | 0.891 |
| Weighted FedAvg | 0.660 ± 0.011 | 0.583 ± 0.027 | 0.892 |
| **FedDrift-PH** | **0.675 ± 0.013** | **0.595 ± 0.025** | 0.892 |
| FedDrift-ADWIN | 0.674 ± 0.012 | 0.594 ± 0.025 | 0.892 |

| Finding | Result | In plain words |
|---|---|---|
| Gain over FedAvg | +0.011, in 10 of 10 seeds (p < 0.0001) | Small but consistent |
| AUC | Differs by at most 0.0004 | Students are ranked by risk about as well as before. The gain is at the default cut-off |
| Neural network (MLP) | 0.793 with FedAvg, 0.786 with FedDrift-PH | More accurate than logistic regression, but drift weighting did not help it |
| Dropping drifting institutions | F1 falls to 0.448 | Turning an institution down works. Cutting it out does not |
| Steeper weighting (exponential) | 0.686 | Better than our default rule, which we kept because it is the most cautious |

### Graphs

<table>
  <tr>
    <td align="center" width="50%"><b>Score after each round</b></td>
    <td align="center" width="50%"><b>Who gets how much say, and which rule works</b></td>
  </tr>
  <tr>
    <td align="center"><a href="docs/images/f1-by-round.png"><img src="docs/images/f1-by-round.png" width="400" alt="Out-of-distribution macro-F1 over 20 rounds for the four strategies"></a></td>
    <td align="center"><a href="docs/images/weights-and-ablation.png"><img src="docs/images/weights-and-ablation.png" width="400" alt="Weight given to each institution, and results for different weighting rules"></a></td>
  </tr>
</table>

### Do the reasons stay steady?

<p align="center">
  <img src="docs/images/explanation-drift.png" alt="Explanation drift per round for federated, local-only and neural network models" width="480">
</p>

- **In the federated model,** feature importance changes by a cosine distance of about 0.0001 per
  round.
- **When a new term's data arrives,** colleges training alone see about 15 times the federated
  model's peak change. After that settles, the two are level.
- **The neural network** is more accurate, but its explanations move about 30 times more.

<p align="center">
  <img src="docs/images/divider.svg" width="100%" alt="">
</p>

## What makes it different

- **It turns drifting institutions down, not off.** Every institution keeps a say in every round it
  joins.
- **It sends one extra number for drift.** The drift score is a single value, not data.
- **It does not assume bigger is better.** Weighting by dataset size did worse than equal weights.
- **It checks its reasons as well as its accuracy.** Explanation drift is measured every round.

## How it works

<p align="center">
  <img src="docs/images/architecture.png" width="100%" alt="One round of FedDrift-Edu: each institution trains locally and sends model parameters, a drift score and a SHAP summary to the server, which weights, combines and logs them">
</p>

```mermaid
flowchart LR
    D[Student data<br>stays at the college] --> T[Local training]
    D --> R[Drift detector<br>score 0 to 1]
    D --> X[SHAP summary]
    T --> W[Server: weight by drift<br>and combine]
    R --> W
    X --> E[Explanation drift check]
    W --> G[New shared model]
    W --> L[Audit log]
    E --> L
    G -- next round --> D
```

**Data:** the Open University Learning Analytics Dataset (OULAD), split into four simulated
institutions. After cleaning it has 177,422 student-weeks from 6,826 students, with 16 features. A
student counts as at-risk if their final result was Fail or Withdrawn.

| Institution | Modules | Presentation | Share of training rows | Joins |
|---|---|---|---|---|
| A | CCC, DDD | 2013B | 16% | Round 1 |
| B | EEE, FFF | 2013B | 22% | Round 1 |
| C | CCC, DDD | 2014B | 35% | Round 6 |
| D | EEE, FFF | 2014B | 27% | Round 6 |

**Main settings:** 20 rounds, 5 local epochs, seeds 0–9. Page-Hinkley uses λ = 50, δ = 0.005 and
α = 0.9999. ADWIN uses δ = 0.002.

**Built with:** scikit-learn 1.6, River 0.21, shap 0.49 and PyTorch 2.8. Aggregation was checked
against Flower 1.6.

<p align="center">
  <img src="docs/images/divider.svg" width="100%" alt="">
</p>

## Limits

- **The federation is simulated.** It uses one public dataset and four institutions, so results may
  not carry over to real colleges.
- **The gain is at a fixed cut-off.** A college that tunes its own alert threshold should expect
  less benefit.
- **There is no formal privacy guarantee.** Model parameters can leak information about training
  data. Differential privacy and secure aggregation are not built yet.
- **Drift scores are self-reported,** so a dishonest institution could send a false one.
- **A drift score is not a label for new data.** The detector mostly flagged institutions B and D,
  which share modules, not the two that joined later.

## Find out more

| If you want to | Read |
|---|---|
| Understand the method and every experiment | The paper, cited below |
| See the architecture | [Architecture figure](docs/images/architecture.png) |
| Get the data | [OULAD](https://analyse.kmi.open.ac.uk/open_dataset) |

**Paper:** N. Sathish and Jai Vinita L, "FedDrift-Edu: Drift-Aware Federated Learning for Temporally
Robust At-Risk Student Prediction Under DPDP Compliance," ICISCS 2026.

**Authors:** Namita Sathish and Jai Vinita L, School of Computer Science and Engineering, Vellore
Institute of Technology, Chennai.

Our method is not related to the FedDrift algorithm by Jothimurugesan et al. (2023), which trains
several global models instead of one.

Thanks to the Open University Knowledge Media Institute for releasing OULAD. The PNG figures are from
the paper.

<p align="center">
  <img src="docs/images/footer.svg" width="100%" alt="An exam sheet that reads: Drift happens. Turn it down, not off. Paper boats float along the bottom">
</p>

<p align="center">
  <a href="https://namitasathish.vercel.app">Namita&nbsp;Sathish</a>&nbsp;·
  <a href="https://github.com/namitasathish/FedDrift-Edu/issues">Report&nbsp;an&nbsp;issue</a>
</p>
