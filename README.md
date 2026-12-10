# Customer Churn Decision Support System

مشروع Data Mining & Machine Learning: نظام بيتنبأ إذا الزبون رح يترك شركة الاتصالات، عشان فريق الاحتفاظ بالزبائن يتواصل معه قبل ما يترك.

تفاصيل المشكلة وتكلفة الأخطاء والداتا موجودة بملف `docs/problem_definition.md`.

## التشغيل

```bash
pip install -r requirements.txt
streamlit run app.py         # بيشغّل التطبيق
```

إعادة إنتاج النتائج:

```bash
python src/make_split.py            # مرة وحدة بس، والـ split جاهز أصلًا
python src/nour_knn_verify.py       # KNN من الصفر مقابل sklearn
python src/nour_exp1_scaling.py     # التجربة 1
python src/nour_exp2_features.py    # التجربة 2
```

> ⚠️ **لا تشغّلي `src/smoke_test.py`** بعد ما انحفظ الموديل النهائي، لأنه بيكتب موديل مؤقت فوق `models/model.joblib`.

## هيكل المشروع

```
app.py               تطبيق Streamlit
data/raw/            الداتا الأصلية، ما بتنعدّل
data/processed/      train.csv و test.csv (ثابتين، ما حدا يغيّرهم)
src/config.py        الإعدادات المشتركة: SEED، أسماء الأعمدة، تكلفة الأخطاء
src/make_split.py    بيعمل الـ split
src/preprocessing.py load_train() و load_test() و build_preprocessor()
src/evaluate.py      evaluate() و best_threshold()
src/smoke_test.py    اختبار الإعداد المبدئي (بيكتب موديل مؤقت)
src/nour_*.py        KNN من الصفر، التجربة 1، التجربة 2
src/tasneem_*.py     الموديلات، التجارب 3 و4 و5
notebooks/           الـ EDA
models/              الموديل النهائي (model.joblib) والـ threshold (threshold.json)
docs/                تعريف المشكلة، الـ data dictionary، سجل التجارب، الرسومات
```

## قواعد الشغل

1. **ممنوع تعديل** `config.py` و`train.csv` و`test.csv` إلا باتفاق بيناتنا.
2. **ممنوع استخدام `load_test()`** إلا بالتقييم النهائي، وبالتجربة 5 على نسخ من الداتا.
3. أي preprocessing لازم يكون جوّا `Pipeline`، عشان يتعمله fit على بيانات التدريب بس.
4. كل تجربة بتنكتب بملف `docs/experiment_log.md`، حتى الفاشلة.
5. كل وحدة بتعمل commits من حسابها وبملفاتها الخاصة.

## مثال استخدام

```python
from sklearn.pipeline import Pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from config import SEED
from preprocessing import load_train, build_preprocessor
from evaluate import evaluate

X, y = load_train()
model = Pipeline([("prep", build_preprocessor(scale=True)),
                  ("clf", KNeighborsClassifier(n_neighbors=15))])
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
score = cross_val_predict(model, X, y, cv=cv, method="predict_proba")[:, 1]
print(evaluate(y, score))
```

## توزيع الشغل

**نور** (ملفات `src/nour_*.py` و`notebooks/nour_eda.ipynb` و`app.py`):
- EDA مفصّل وملف `docs/data_dictionary.md`
- KNN من الصفر بـ NumPy ومقارنته مع sklearn
- التجربة 1: raw مقابل scaled
- التجربة 2: feature selection أو PCA
- تطبيق Streamlit

**تسنيم** (ملفات `src/tasneem_*.py`):
- الـ baseline والموديلات الخمسة
- التجربة 3: ضبط الـ hyperparameters وunder/overfitting
- التجربة 4: المقاييس واختيار الـ threshold
- التجربة 5: اختبار التحمّل
- تحليل الأخطاء واختيار الموديل النهائي (Random Forest، threshold = 0.18)

## نتائج الإعداد المبدئي (5-fold CV على التدريب، threshold = 0.5)

| Model | Recall | F1 | ROC-AUC | Cost / customer |
|---|---|---|---|---|
| Baseline (most frequent) | 0.000 | 0.000 | 0.500 | 1.327 |
| Logistic Regression | 0.543 | 0.593 | 0.846 | 0.683 |