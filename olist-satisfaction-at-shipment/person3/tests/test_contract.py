"""Small public, data-free contract checks for the installed distribution."""
import importlib
from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from olist_person3.data import Partition
from olist_person3.evaluation import aligned_probabilities, predictions, sensitivity, validation_metrics
from olist_person3.integration import baseline, BASELINES
from olist_person3.models import sample_weights
from olist_person3.protocols import allocate
from olist_person3.settings import COMMON, WIDE, FROZEN, INVENTORY, CONFIG, read
from olist_person3.ablate import groups


@pytest.mark.parametrize("name", ["cohorts","training","summarize","refine","compare","evaluate","explain","ablate"])
def test_workflow_import(name):
    assert importlib.import_module("olist_person3."+name)


def test_frozen_contract():
    assert len(COMMON)==56 and len(WIDE)==62 and WIDE[:56]==COMMON
    assert set(sum(groups(FROZEN["registry"]).values(),[]))==set(COMMON)
    assert [FROZEN["cohorts"][k]["rows"] for k in ("train","val")]==[75070,4107]
    assert FROZEN["reserved"]["n"]==12917
    primary=INVENTORY["candidates"][INVENTORY["selected"]["multiclass"]]
    fitted=read(CONFIG/"primary_fitted.json")
    assert primary["rounds"]==fitted["iterations"]==500 and fitted["trees"]==1500
    assert all(fitted["estimator"][k]==v for k,v in primary["params"].items())
    assert len(BASELINES)==6 and baseline(BASELINES[3]).max_depth==4


def test_temporal_boundaries():
    p=pd.to_datetime(["2018-05-01","2018-05-01","2018-06-01"])
    h=pd.to_datetime(["2018-05-30","2018-06-01","2018-07-01"])
    a=pd.to_datetime(["2018-06-01","2018-06-02","2018-07-04"])
    meta=pd.DataFrame({"purchase_ts":p,"carrier_handoff_ts":h,"review_answer_ts":a})
    assert allocate(meta,0).tolist()==["training_label_delayed","val","test"]


def test_scoring_and_tie_order():
    idx=pd.Index(["z","b","a","d"])
    y=pd.Series([2,1,0,2],index=idx)
    part=Partition("validation",pd.DataFrame({"x":1},index=idx),y,pd.DataFrame(index=idx))
    probs=np.tile([.3,.2,.5],(4,1))
    frame=predictions(part,pd.DataFrame(probs,index=idx,columns=[1,0,2]),"fixture")
    assert frame.loc[frame.risk_rank.eq(1),"order_id"].item()=="a"
    assert validation_metrics(frame)["top_10_percent"]["identified"]==1
    result=sensitivity(frame)
    assert (result["queue_min"],result["queue_max"],result["queue_expected"])==(0,1,.25)
    np.testing.assert_allclose(aligned_probabilities(probs,[1,0,2],4)[0],[.2,.3,.5])
    with pytest.raises(ValueError):
        validation_metrics(frame.assign(risk_rank=1))
    with pytest.raises(ValueError):
        validation_metrics(frame.assign(split="test"))


def test_weights_reflect_only_supplied_training_labels():
    y=pd.Series([0,1,2,2,2])
    weights=sample_weights(y,"balanced")
    for k in range(3):
        assert weights[y==k].sum()==pytest.approx(len(y)/3)

