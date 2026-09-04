# Deidentified matched study data

Release 1.1.0 includes `data/matched_responses.csv`: 10,432 rows representing
1,304 students in 20 teacher groups and eight matched questions per student.

The file retains exactly five fields:

| Field | Contents |
|---|---|
| teacher_id | Newly randomized group code, G001 through G020 |
| student_id | Newly randomized student code, P0001 through P1304 |
| item_id | Question identifier defined in codebook.csv |
| pre | Pre response, integer from −3 to +3 |
| post | Post response, integer from −3 to +3 |

Teacher names were removed. Existing teacher and student identifiers were replaced
with randomly assigned codes, and rows were sorted by the new codes. No mapping
from old to new identifiers was exported or included. There are no names, email
addresses, school names, demographic fields, timestamps, or free-text responses
in this CSV. Random group and student codes preserve only the relationships needed
for the nested model. These are study linkage codes, not identities.

Question identifiers and all pre/post response values were checked unchanged before
the source CSV was replaced. `change` is recomputed as `post - pre` by the analysis.
The duplicate descriptive labels and match-type fields were removed from the data;
the question codebook supplies that information.

The full analysis was rerun after recoding. The overall estimate, eight item tests,
Holm correction, descriptive means and SDs, and sensitivity analyses reproduce the
previous results within numerical tolerance. Reordering groups/students can change
last-digit floating-point results and the numbering of teacher omission runs.
The released results were regenerated from this cleaned CSV, whose SHA-256 checksum
appears in `data/deidentification_audit.json` and `results/study/model_audit.json`.

This is the already matched complete analytic sample. Original workbooks, name
matching records, excluded/unmatched responses and identity linkage files are not
part of the repository. Removing direct identifiers does not guarantee that
identification would be impossible using outside information.
