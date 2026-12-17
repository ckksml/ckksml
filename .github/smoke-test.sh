#!/usr/bin/env bash
# Installs the built distributions the way users do, in clean environments outside the repository, and
# runs the examples against the installed package: catches files missing from the wheel or the sdist.
# Usage: .github/smoke-test.sh <folder with the .whl and .tar.gz>
set -euo pipefail
dist="$(cd "$1" && pwd)"
wheel="$(ls "$dist"/*.whl)"
sdist="$(ls "$dist"/*.tar.gz)"
examples="$(cd "$(dirname "$0")/../examples" && pwd)"
readme="$(cd "$(dirname "$0")/.." && pwd)/README.md"
work="$(mktemp -d)"
cd "$work"

python -m venv wheel-env
wheel-env/bin/pip install -q --upgrade pip
wheel-env/bin/pip install -q --extra-index-url https://download.pytorch.org/whl/cpu "${wheel}[xgboost,torch]"
wheel-env/bin/python -c "
import ckksml, ckksml.sklearn, ckksml.xgboost, ckksml.torch, ckksml.deployment
assert '/site-packages/' in ckksml.__file__, ckksml.__file__
print('ckksml', ckksml.__version__, 'from', ckksml.__file__)"
echo "== the first example of README.md"
python -c "import re, sys; print(re.search(r'\`\`\`python\n(.*?)\`\`\`', open(sys.argv[1]).read(), re.S).group(1))" \
  "$readme" > readme_example.py
wheel-env/bin/python readme_example.py
for example in quickstart deployment private_bounds; do
  echo "== examples/$example.py"
  wheel-env/bin/python "$examples/$example.py"
done
echo "== examples/colab_quickstart.ipynb (its code cells, without the pip install)"
python -c "
import json, sys
cells = json.load(open(sys.argv[1]))['cells']
print('\n\n'.join(''.join(c['source']) for c in cells
                  if c['cell_type'] == 'code' and not ''.join(c['source']).startswith('!')))" \
  "$examples/colab_quickstart.ipynb" > notebook.py
wheel-env/bin/python -W error::UserWarning notebook.py

python -m venv sdist-env
sdist-env/bin/pip install -q --upgrade pip
sdist-env/bin/pip install -q "$sdist"
sdist-env/bin/python "$examples/quickstart.py"
