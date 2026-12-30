"""The E-cadherin mice of Fig. 5 and fig. S5: 5 control, 6 Ecad-het and 6 Ecad-homo mice. Each was imaged on day 3 and day 17.

MICE: name of the mouse: (genotype, the image pipeline's folder of the mouse, its name in the pipeline's tables, imaged fields,
{day: name of the visit's folder}). FIELDS: every field at every visit (56 in all).
One field (field1), two or three (ROI1 to ROI3) of each mouse are analyzed."""
from common.settings import ECAD, lab_name

SUPRA, EDU = "snapshot/Ecad/suprabasal_ablation", f"snapshot/Ecad/EDU_ablation/{lab_name('Ecad EDU ablation')}"
BATCH_1, BATCH_2 = (f"snapshot/Ecad/CreER_arch/{lab_name(f'Ecad batch {k}')}" for k in (1, 2))
ONE, TWO, THREE = (lab_name("field1"),), ("ROI1", "ROI2"), ("ROI1", "ROI2", "ROI3")
WEEKS, DAYS = {3: "0h", 17: "2weeks"}, {3: lab_name("D3"), 17: lab_name("D17")}


def supra(folder, name):
    return f"{SUPRA}/{folder}/hpc_analysis/{name}", name, ONE, WEEKS


def batch(folder, name, fields, visits=DAYS):
    return f"{folder}/{name}/hpc_analysis", name, fields, visits


MICE = {
    ECAD[5].dash: ("CTR", *supra("CTR", ECAD[5].folder)),
    ECAD[1].dash: ("CTR", *supra("CTR", ECAD[1].folder)),
    ECAD[6].dash: ("CTR", *supra("CTR", ECAD[6].folder)),
    ECAD[4].dash: ("CTR", *batch(BATCH_1, ECAD[4].folder, TWO)),
    ECAD[3].dash: ("CTR", *batch(BATCH_1, ECAD[3].folder, THREE)),
    ECAD[11].dash: ("Ecad-het", *supra("Ecad_het", ECAD[11].folder)),
    ECAD[12].dash: ("Ecad-het", *supra("Ecad_het", ECAD[12].folder)),
    ECAD[7].dash: ("Ecad-het", *batch(BATCH_1, ECAD[7].folder, THREE)),
    ECAD[8].dash: ("Ecad-het", *batch(BATCH_1, ECAD[8].folder, THREE)),
    ECAD[9].dash: ("Ecad-het", *batch(BATCH_1, ECAD[9].folder, THREE)),
    ECAD[15].dash: ("Ecad-homo", *supra("Ecad_cKO", ECAD[15].folder)),
    ECAD[16].dash: ("Ecad-homo", *supra("Ecad_cKO", ECAD[16].folder)),
    ECAD[2].dash: ("Ecad-homo", *supra("Ecad_cKO", ECAD[2].folder)),
    ECAD[17].dash: ("Ecad-homo", *supra("Ecad_cKO", ECAD[17].folder)),
    ECAD[13].dash: ("Ecad-homo", *batch(BATCH_2, ECAD[13].folder, THREE)),
    ECAD[10].dash: ("Ecad-het", *batch(EDU, ECAD[10].folder, ONE, WEEKS)),
    ECAD[14].dash: ("Ecad-homo", *batch(EDU, ECAD[14].folder, ONE, WEEKS)),
}
FIELDS = [(mouse, field, day) for mouse, m in MICE.items() for field in m[3] for day in (3, 17)]
