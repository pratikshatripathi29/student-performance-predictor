# Dataset dictionary (UCI Student Performance, Mathematics)

Source: https://archive.ics.uci.edu/dataset/320/student+performance · Cortez & Silva (2008) · CC BY 4.0
395 rows × 33 columns. Missing values in this copy: `Mjob` (9), `famrel` (16); no duplicate rows.

| Column | Meaning | Values |
|---|---|---|
| school | School | GP, MS |
| sex | Sex | F, M |
| age | Age | 15-22 |
| address | Home type | U urban, R rural |
| famsize | Family size | LE3 (≤3), GT3 (>3) |
| Pstatus | Parents' cohabitation | T together, A apart |
| Medu / Fedu | Mother's / father's education | 0 none, 1 primary, 2 5th-9th grade, 3 secondary, 4 higher |
| Mjob / Fjob | Mother's / father's job | teacher, health, services, at_home, other |
| reason | Reason for choosing school | home, reputation, course, other |
| guardian | Guardian | mother, father, other |
| traveltime | Home-school travel time | 1 <15 min, 2 15-30, 3 30-60, 4 >1 h |
| studytime | Weekly study time | 1 <2 h, 2 2-5 h, 3 5-10 h, 4 >10 h |
| failures | Past class failures | 0-3 (3 = 3 or more) |
| schoolsup | Extra school support | yes/no |
| famsup | Family educational support | yes/no |
| paid | Paid extra classes (maths) | yes/no |
| activities | Extra-curricular activities | yes/no |
| nursery | Attended nursery | yes/no |
| higher | Wants higher education | yes/no |
| internet | Internet at home | yes/no |
| romantic | In a relationship | yes/no |
| famrel | Family relationship quality | 1 very bad - 5 excellent |
| freetime | Free time after school | 1-5 |
| goout | Going out with friends | 1-5 |
| Dalc / Walc | Workday / weekend alcohol | 1 very low - 5 very high |
| health | Current health | 1 very bad - 5 very good |
| absences | School absences | 0-93 |
| G1, G2 | 1st / 2nd period grade | 0-20 |
| G3 | Final grade (**used only to create the label**) | 0-20 |

Brief → dataset mapping: attendance → `absences`; previous marks → `G1`, `G2`; study hours → `studytime`;
assignment scores → not available in this dataset.
Note: G1/G2 correlate strongly with G3 (r ≈ 0.80 / 0.90), which the dataset authors also point out.
