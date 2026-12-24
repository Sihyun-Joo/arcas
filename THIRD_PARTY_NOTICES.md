# Third-party notices

ARCAS itself is distributed under the MIT License in [`LICENSE`](LICENSE).
The parts below come from, or follow, other projects.

| Part of ARCAS | Source | License | Changes in ARCAS |
| --- | --- | --- | --- |
| `assets/databases/adsorbates/adsorbates.pkl`, ids 0–85 | OC20 adsorbate database, [Open-Catalyst-Dataset](https://github.com/Open-Catalyst-Project/Open-Catalyst-Dataset) (`ocdata`) | MIT | Reference energies removed. Ids 86 (`*CO2`) and 87 (`*OCH*O`) were added by ARCAS |
| Surface-reconstruction rule (anomaly code 4) in `src/arcas/adsorption/anomalies.py` | `DetectTrajAnomaly.has_surface_changed()` in [fairchem](https://github.com/facebookresearch/fairchem) | MIT | Follows the same rule with ARCAS configuration and bond counts |

Packages that ARCAS only imports (ASE, pymatgen, SevenNet and others) are not
included in this repository and keep their own licenses.

## License text for the parts above

```text
MIT License

Copyright (c) Facebook, Inc. and its affiliates.   (Open-Catalyst-Dataset)
Copyright (c) Meta, Inc. and its affiliates.       (fairchem)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
