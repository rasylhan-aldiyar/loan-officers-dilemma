# Viva preparation — Variant 5, The Loan Officer's Dilemma

Format (15 min): 0–3 thesis · 3–9 methods · 9–13 judgement · 13–15 unseen scenario. No slides.
Every number below comes from `results/` and can be re-run with the scripts.

---

## 1. Opening statement (3 minutes)

**EN**

My thesis is: *removing the gender column does not remove gender.* I tested it on German Credit: 1,000 loans, 30 % bad.

**Evidence for.** The 19 features I keep predict the sex code with AUC 0.71. A model trained without the column still
approves "women" 4.8 ± 1.1 points less often than "men". With the column the gap is 8.8 points, so removing it halves
the gap but does not close it. Sex leaks mainly through **age**, employment duration and housing. Even my VAE, which
never saw sex, encodes it in its latent space (AUC 0.68).

**Evidence against.** The model's score barely separates the sexes (AUC 0.53). The 95 % interval of the remaining gap
almost touches zero. And the dataset's "female" code also contains single men, as Grömping showed in 2019. So my
honest verdict is: **partly true**.

**The bigger finding.** The largest unfairness in this model is not sex but **age**. Applicants under 25 are approved 16
points less often, and good young payers are refused most (equalized-odds gap 0.22 in the sex × age subgroup). My sex
mitigation does not fix it, and I say so in the Model Card.

**What I built around it.** Customer segments that survive a null-model test. A CVAE and a WGAN-GP compared with SMOTE,
including a privacy check. Reweighing with a trade-off curve. And a FastAPI service with tests, CI, MLflow and drift
monitoring. The API refuses to accept sex, never rejects automatically, and can be rolled back with one command.

**RU**

Мой тезис: *удаление колонки пола не удаляет пол.* Проверял на German Credit: 1000 кредитов, 30 % плохих.

**За.** По 19 оставшимся признакам пол угадывается с AUC 0.71. Модель без колонки всё равно одобряет «женщин» на
4.8 ± 1.1 п.п. реже. С колонкой разрыв 8.8 п.п., то есть удаление сокращает разрыв вдвое, но не до нуля. Пол
просачивается в основном через **возраст**, стаж и тип жилья. Даже VAE, который пол не видел, кодирует его в латентном
пространстве (AUC 0.68).

**Против.** Сам скор модели почти не различает пол (AUC 0.53). 95 %-интервал оставшегося разрыва почти касается нуля.
А код «female» в датасете содержит и холостых мужчин (Grömping, 2019). Поэтому честный вывод: **тезис верен частично**.

**Главная находка.** Сильнейшая несправедливость здесь не по полу, а по **возрасту**. Людей младше 25 одобряют на 16
п.п. реже, а хороших молодых заёмщиков отклоняют чаще всех (EO-разрыв 0.22 для подгрупп пол × возраст). Моя
митигация по полу это не исправляет, и я пишу об этом в Model Card.

**Что построено вокруг тезиса.** Сегменты клиентов, которые прошли проверку против null-модели. CVAE и WGAN-GP в
сравнении со SMOTE, включая проверку приватности. Reweighing с кривой компромисса. API на FastAPI с тестами, CI, MLflow
и мониторингом дрейфа. API не принимает поле пола, никогда не отказывает автоматически и откатывается одной командой.

---

## 2. Methods in plain words (EN / RU)

**Clustering.** *k-means* puts each point to the nearest of k centres and minimises the within-cluster spread; it
assumes round clusters of similar size. *Ward* merges groups bottom-up with the smallest increase in variance; it is
deterministic. *GMM* is a soft k-means with Gaussian shapes and gives a likelihood, hence BIC.
/ *k-means* — ближайший из k центров; предполагает «круглые» кластеры. *Ward* — иерархическое слияние с минимальным
ростом дисперсии. *GMM* — мягкий k-means из гауссиан, даёт BIC.

**Choosing k.** Silhouette (separation vs cohesion), Calinski–Harabasz (between/within variance), Davies–Bouldin
(similarity to the nearest cluster, lower is better), BIC and bootstrap ARI (stability). They disagreed, so I used a rank
sum of four criteria → k = 4. / Критерии разошлись (силуэт → 2, DB → 7), поэтому сумма рангов четырёх критериев → k = 4.

**ARI.** Agreement of two partitions corrected for chance: 1 = identical, 0 = random. I fit on 20 bootstrap samples and
compare with the full-data labels. / ARI — совпадение двух разбиений с поправкой на случайность.

**PCA vs t-SNE.** PCA is linear and keeps global distances (17 components = 80 % of the variance). t-SNE keeps only local
neighbours: distances between islands and island sizes mean nothing, and the picture changes with perplexity.
/ PCA линейный и сохраняет глобальные расстояния; t-SNE сохраняет только соседей, расстояния между «островами»
ничего не значат.

**VAE.** An encoder maps a customer to a distribution in latent space; the decoder reconstructs. Loss = reconstruction +
β·KL. *Conditional*: the label is fed to both, so I can ask for "bad" customers. / Энкодер → распределение в латентном
пространстве → декодер. Потери = реконструкция + β·KL. Условный: метка подаётся на вход.

**WGAN-GP.** A generator vs a critic that estimates the Wasserstein distance; the gradient penalty keeps the critic
1-Lipschitz, so training is more stable than a plain GAN. Gumbel-softmax handles categories.
/ Генератор против критика, оценивающего расстояние Вассерштейна; штраф на градиент стабилизирует обучение.

**SMOTE.** Creates a new point on the line between a minority point and one of its k nearest minority neighbours. It is
simple and strong, but it creates near-copies of real customers. / Точка на отрезке между соседями миноритарного класса,
то есть почти копия реального клиента.

**Fairness metrics.** *Demographic parity difference* = gap in approval rates. *Disparate impact* = ratio (the "80 %
rule"). *Equalized odds difference* = the larger of the gaps in TPR (good payers approved) and FPR (bad payers approved).
DP ignores labels; EO uses labels, which may themselves be biased. / DP — разрыв в доле одобрений; EO — разрыв в TPR/FPR,
зависит от исторических меток.

**Bootstrap CI.** Resample applicants with replacement 1,000 times, recompute the metric, and take the 2.5 % and 97.5 %
percentiles. / 1000 перевыборок с возвращением, берём 2.5 % и 97.5 % перцентили.

**Proxy feature.** A feature that predicts the protected attribute. Test: predict sex from each feature alone and from
all together (AUC). / Признак, по которому угадывается защищённый атрибут.

**Trade-off.** Reweighing strength 0 → 3: DP falls 0.048 → 0.028 at strength 2 while accuracy stays 0.750–0.751. A
separate threshold for women reaches DP 0.009, but lowering it further makes EO grow up to 0.25 and accuracy fall to
0.740. / Справедливость по одной метрике оплачивается другой метрикой.

**PSI / KS.** PSI = Σ (cur − ref)·ln(cur/ref) over bins; < 0.1 stable, 0.1–0.25 watch, > 0.25 alert. KS = maximum gap
between two empirical CDFs, with a p-value. / PSI — сдвиг распределения по бинам; KS — максимум разницы функций
распределения.

---

## 3. The 10 typical questions from the assignment

**1. Your silhouette is high. Why might the clusters not be real?**
EN: My best silhouette was at k = 2 (0.157), but 20 column-shuffled datasets with no structure gave 0.145 ± 0.036 (p =
0.71), and its stability was the same as the null's. One-hot columns and skewed amounts create "separation" by
themselves. k = 4 beat every null (0.129 vs 0.098 ± 0.006) and is stable (ARI 0.86 vs 0.49).
RU: Лучший силуэт — у k=2, но на перемешанных данных без структуры силуэт такой же (p=0.71). k=4 обгоняет все 20
null-моделей и стабилен.

**2. Why k-means and not DBSCAN? Where would DBSCAN break?**
EN: The data is 57-dimensional with one-hot columns, where distances concentrate and density is almost uniform. One eps
does not fit dense consumer loans and sparse big-ticket loans at once, so DBSCAN gives one blob plus noise, or many tiny
clusters. It has no predict for new applicants, which the API needs. It would also mark the big-ticket loans as noise —
the riskiest segment.
RU: В 57-мерном one-hot пространстве плотность почти равномерная, одного eps не хватит; нет predict для API; рискованные
крупные кредиты ушли бы в «шум».

**3. Can you trust distances in t-SNE?**
EN: No. Only local neighbourhoods. My t-SNE of a *single Gaussian* shows "clusters"; the sharpest real island is just
`people_liable = 2`. I chose k in PCA space, not from the picture.
RU: Нет. t-SNE одной гауссианы тоже рисует «кластеры». k выбирал в PCA-пространстве, а не по картинке.

**4. What happened when you increased β?**
EN: KL fell from 18.6 to almost 0. Active latent units fell 8 → 0 (posterior collapse from β = 4), samples became
average and repetitive (73 % distinct at β = 8), and C2ST went to 0.999. The best was β = 0.5 (C2ST 0.56). β = 0.1
over-fits. I used β = 1; I would switch to 0.5.
RU: KL→0, активные латентные единицы 8→0 (коллапс апостериорного распределения), образцы одинаковые. Лучше всего
β=0.5.

**5. How do you know the GAN has not collapsed?**
EN: It has, **partially**. Concrete test: the GAN never produces 21 % of the real categories with frequency ≥ 1 % (CVAE
6 %, SMOTE 1 %), although none of the 10 k-means cells are empty and samples are distinct. So it covers the main modes
and drops rare ones (rare purposes, job types).
RU: Частично да: 21 % реальных категорий GAN никогда не генерирует. Основные моды покрыты, редкие потеряны.

**6. Did synthetic data really help? What is the uncertainty?**
EN: Not for ranking: AUC paired Δ vs no oversampling is −0.015 ± 0.008 (CVAE) and −0.019 ± 0.019 (GAN), over 5 splits.
Recall on bad loans rose by +0.15, but random duplication raised it by +0.21, so it is a threshold effect. TSTR 0.76 vs
0.79 on real data.
RU: Для AUC — нет (Δ около −0.015 по 5 разбиениям). Рост recall — эффект порога: простое дублирование даёт больше.

**7. Which fairness metric did you choose and what does it cost the others?**
EN: Demographic parity for selection, with equalized odds as a guardrail. Reweighing (strength 2) improves both (DP
0.048 → 0.028, EO 0.046 → 0.036) at −0.1 pp accuracy. Group thresholds reach DP 0.009, but pushing further raises EO to
0.25: equal approval rates force approving more bad payers in one group. When base rates differ (64.8 % vs 72.3 % good),
DP and EO cannot both be zero.
RU: DP как цель, EO как ограничитель. При разных базовых долях DP и EO одновременно нулю не равны.

**8. Who could be harmed, and would you sign the Model Card?**
EN: Young applicants (DP 0.13 remains after mitigation; good young men approved at TPR 0.70 vs 0.90 for older men),
people with short employment, and women through proxies. I would sign **for decision support with human review and
appeal**, after compliance reviews the age gap. Not for automated decline.
RU: Молодые, люди с коротким стажем, женщины через прокси. Подписал бы только для поддержки решений с человеком в
контуре.

**9. Your PSI alert fired. Data drift or concept drift? What first?**
EN: PSI on inputs sees only **data** drift. My concept-only simulation kept every PSI at 0.10 while AUC fell 0.76 →
0.64. First: check whether it is a pipeline bug (schema, units). Then look at which features moved and at the score PSI,
and route more cases to humans. Concept drift is confirmed only with matured labels, months later. Rolling back does not
fix a changed world.
RU: PSI видит только дрейф данных. Сначала проверить, не баг ли это пайплайна; потом какие признаки сдвинулись. Concept
drift подтверждается только метками.

**10. What does CI check and what does it miss?**
EN: Checks: ruff lint; retraining from raw data; 17 tests (validation, the rejected `sex` field, determinism, monotonic
risk, PSI/KS, fairness formulas, reweighing identity); the drift script; Docker build plus a container smoke test.
Misses: model-quality and fairness *regression gates* (no failure if AUC or DP worsens), the Stage 2 generators (too
slow), notebooks, security scanning and load tests.
RU: Проверяет линт, тесты, переобучение, сборку Docker. Не проверяет ухудшение AUC/DP, этап 2 и ноутбуки.

---

## 4. Ten more likely questions

1. **Why logistic regression, not XGBoost?** Gradient boosting had the same AUC (0.79). LR is explainable per feature,
   stable on 1,000 rows, and easy to audit. / Та же точность, но объяснимее.
2. **Why is the "sex" variable unreliable?** In the corrected South German data, code A92 = women non-single **plus**
   men single. So part of my "gender" effect may be marital status or age. / Код смешивает женщин и холостых мужчин.
3. **Why reweighing, not thresholds?** Thresholds need sex at decision time, which is disparate treatment. Reweighing uses
   it only in training. / Пороги требуют пол при решении — это прямая дискриминация.
4. **Why is age a model feature if it is protected?** It is predictive and allowed actuarially in some regimes, but it is
   the main risk. This is an open legal question, flagged in the Model Card. / Открытый вопрос для юристов.
5. **Data leakage?** The preprocessor and generators are fitted on the training split only; fairness uses out-of-fold
   predictions; the test split is never used for training. / Препроцессор и генераторы — только на train.
6. **Why out-of-fold instead of one test set?** 200 test rows give very wide intervals; OOF scores all 1,000
   applicants with models that did not see them. / Узкие интервалы на всех 1000.
7. **SMOTE had the best C2ST. Why not use it?** Because it is near-copying: 99.8 % of SMOTE samples are closer to a real
   customer than 95 % of unseen customers, and there are exact copies. Good quality score, bad privacy. / Почти копии.
8. **Why are your segments not risk classes?** Clustering never saw the label; bad rates per segment (18–50 %) are a
   by-product. / Кластеризация не видела метку.
9. **What would you do with more time?** Run β = 0.5, use differential privacy for the generators, add an age
   mitigation, use the corrected South German data, add fairness regression gates to CI, deploy to HF Spaces.
10. **What failed?** SMOTENC produced near-uniform categories in my environment, so I replaced it with SMOTE in the
    encoded space. The GAN drops rare categories. k = 2 looked best and was meaningless.
11. **How is the threshold 0.5 justified?** It is a neutral default for the audit. The German Credit cost matrix (a bad
    loan costs 5× a refused good one) would move it to about 0.83; fairness must then be re-measured.
12. **Is the 4.8-point gap statistically significant?** Seed 0: CI [0.002, 0.086], which barely excludes 0. Over seeds
    0.048 ± 0.011. Weak evidence, and I say so.

---

## 5. Unseen scenarios (13–15 min)

* **The data doubles (a new region is added). What breaks first?**
  The drift monitor: the PSI reference no longer matches, so alerts fire on day 1. Then the segmenter: k-means centres
  shift and segment names may swap, so they need refitting and re-naming. Fairness: new group base rates. The model
  itself is fast (LR). Action: separate reference per region, re-audit, retrain.
* **The regulator bans age as a feature.**
  Drop age: my proxy experiment (dropping age, employment, housing) kept AUC at 0.783 and cut the sex gap to 0.019.
  Then re-check that age is not rebuilt through other proxies (duration, job): the same AUC test.
* **A customer asks why she was refused.**
  LR gives per-feature contributions and a counterfactual ("with a duration under 24 months the score passes 0.5"). The
  API returns `refer_to_human_review`, so a human answers. Never cite sex.
* **Defaults double in a recession.**
  Simulated: approvals 71 % → 56 %, AUC 0.76 → 0.66, PSI 0.45. Do not roll back (the old model knows the old world).
  Raise review, collect labels, retrain, re-audit fairness (shocks hit short-employment groups, so young people, hardest).
* **You must share the data with a partner bank.**
  Not SMOTE (copies). CVAE with a DCR check, preferably with differential privacy; share the Model Card and the
  limitations.
* **An auditor brings a new protected attribute (e.g. foreign_worker).**
  The code is generic: pass the new column as the group to `fairness.py` and the bootstrap CIs follow. Note: only 3.7 %
  of applicants are *not* foreign workers (n = 37), so the CIs will be very wide.
