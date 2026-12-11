import numpy as np
import pandas as pd
import pytest

from perturbo.legacy.simulation._support_functions import mudata_filtering

from .conftest import gene_by_element_key, guide_by_element_key, perturb_key, rna_key


@pytest.mark.parametrize("as_frame", [True, False])
def test_mudata_filtering(mdata, as_frame):
    rna = mdata[rna_key]
    original = rna.varm[gene_by_element_key].copy()
    original.iloc[:, :] = 1
    values = original.to_numpy(copy=True)
    values.setflags(write=False)
    if as_frame:
        values = pd.DataFrame(values, index=original.index, columns=original.columns, copy=False)
    rna.varm[gene_by_element_key] = values
    result = mudata_filtering(
        mdata=mdata,
        n_nonzero_trt_thresh=mdata.n_obs + 1,
        gene_by_element_key=gene_by_element_key,
        guide_by_element_key=guide_by_element_key,
        grna_modality=perturb_key,
        rna_modality=rna_key,
    )
    assert result[rna_key].varm[gene_by_element_key].nnz == 0
    np.testing.assert_array_equal(rna.varm[gene_by_element_key], original)
