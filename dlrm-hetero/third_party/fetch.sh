#!/usr/bin/env bash
# Fetch the public DeepRecSys repository (MIT) at the commit dlrm_gen.py was run with. Only needed for T1
# (regenerating the data images); T0 uses the three config files copied to configs/deeprecsys/.
#   DeepRecSys: data_generator/dlrm_data_caffe2.py (random inputs) and models/configs/dlrm_rm{1,2,3}.json
# Meta's facebookresearch/dlrm (dlrm_s_pytorch.py) was used only to cross-check the weight initialization
# order (PLAN.md); it is not imported. Its commit is recorded in dlrm.COMMIT.
set -euo pipefail
cd "$(dirname "$0")"
DRS_URL=${DRS_URL:-https://github.com/harvard-acc/DeepRecSys.git}
[ -d DeepRecSys ] || git clone -q "$DRS_URL" DeepRecSys
git -C DeepRecSys checkout -q "$(cat DeepRecSys.COMMIT)"
for c in 1 2 3; do cmp DeepRecSys/models/configs/dlrm_rm$c.json ../configs/deeprecsys/dlrm_rm$c.json; done
echo "DeepRecSys at $(git -C DeepRecSys rev-parse --short HEAD); configs match configs/deeprecsys/"
