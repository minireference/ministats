import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402
import statsmodels.api as sm  # noqa: E402
import statsmodels.formula.api as smf  # noqa: E402

# SUT
from ministats.plots.regression import plot_pred_bands, plot_reg  # noqa: E402


@pytest.fixture
def simple_df():
    return pd.DataFrame({
        "xrs": np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
        "x2": np.array([2.0, 1.0, 4.0, 3.0, 5.0]),
        "yrs": np.array([2.1, 3.9, 6.2, 8.1, 9.8]),
    })


@pytest.mark.parametrize("formula", ["yrs ~ 1 + xrs", "yrs ~ xrs"])
def test_plot_reg_formula_with_intercept(simple_df, formula):
    lmres = smf.ols(formula, data=simple_df).fit()
    fig, ax = plt.subplots()
    try:
        ret = plot_reg(lmres, ax=ax)
        assert ret is ax
        assert ax.get_xlabel() == "xrs"
        assert ax.get_ylabel() == "yrs"
        assert len(ax.lines) == 1
        line_x, line_y = ax.lines[0].get_data()
        expected_y = lmres.params["Intercept"] + lmres.params["xrs"] * line_x
        assert np.allclose(line_y, expected_y)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("formula", ["yrs ~ 0 + xrs", "yrs ~ xrs - 1"])
def test_plot_reg_formula_without_intercept(simple_df, formula):
    lmres = smf.ols(formula, data=simple_df).fit()
    fig, ax = plt.subplots()
    try:
        ret = plot_reg(lmres, ax=ax)
        assert ret is ax
        assert ax.get_xlabel() == "xrs"
        assert ax.get_ylabel() == "yrs"
        assert len(ax.lines) == 1
        line_x, line_y = ax.lines[0].get_data()
        expected_y = lmres.params["xrs"] * line_x
        assert np.allclose(line_y, expected_y)
    finally:
        plt.close(fig)


def test_plot_reg_sm_ols_inputs(simple_df):
    x_arr = simple_df["xrs"].to_numpy()
    y_arr = simple_df["yrs"].to_numpy()
    cases = [
        (sm.OLS(simple_df["yrs"], simple_df["xrs"]).fit(), "xrs", "yrs", False),
        (sm.OLS(simple_df["yrs"], simple_df[["xrs"]]).fit(), "xrs", "yrs", False),
        (sm.OLS(simple_df["yrs"], sm.add_constant(simple_df["xrs"])).fit(), "xrs", "yrs", True),
        (sm.OLS(simple_df["yrs"], sm.add_constant(simple_df["xrs"], prepend=False)).fit(), "xrs", "yrs", True),
        (sm.OLS(y_arr, x_arr).fit(), "x1", "y", False),
        (sm.OLS(y_arr, sm.add_constant(x_arr)).fit(), "x1", "y", True),
        (sm.OLS(y_arr, sm.add_constant(x_arr, prepend=False)).fit(), "x1", "y", True),
    ]
    for lmres, expected_xlabel, expected_ylabel, has_const in cases:
        fig, ax = plt.subplots()
        try:
            ret = plot_reg(lmres, ax=ax)
            assert ret is ax
            assert ax.get_xlabel() == expected_xlabel
            assert ax.get_ylabel() == expected_ylabel
            assert len(ax.lines) == 1
            line_x, line_y = ax.lines[0].get_data()
            params = np.asarray(lmres.params)
            if has_const:
                const_idx = lmres.model.data.const_idx
                slope_idx = 1 - const_idx
                expected_y = params[const_idx] + params[slope_idx] * line_x
            else:
                expected_y = params[0] * line_x
            assert np.allclose(line_y, expected_y)
        finally:
            plt.close(fig)


@pytest.mark.parametrize("formula", ["yrs ~ 1 + xrs", "yrs ~ 0 + xrs", "yrs ~ xrs - 1"])
def test_plot_pred_bands_formula(simple_df, formula):
    lmres = smf.ols(formula, data=simple_df).fit()
    fig, ax = plt.subplots()
    try:
        ret = plot_pred_bands(lmres, ax=ax, ci_mean=True, alpha_mean=0.1, ci_obs=True, alpha_obs=0.1)
        assert ret is ax
        assert len(ax.collections) == 2
        xgrid = np.linspace(simple_df["xrs"].min(), simple_df["xrs"].max(), 100)
        pred = lmres.get_prediction({"xrs": xgrid})
        ci_mean_expected = pred.conf_int(obs=False, alpha=0.1)
        ci_obs_expected = pred.conf_int(obs=True, alpha=0.1)

        mean_verts = ax.collections[0].get_paths()[0].vertices
        obs_verts = ax.collections[1].get_paths()[0].vertices
        assert np.isclose(mean_verts[:, 1].min(), ci_mean_expected[:, 0].min())
        assert np.isclose(mean_verts[:, 1].max(), ci_mean_expected[:, 1].max())
        assert np.isclose(obs_verts[:, 1].min(), ci_obs_expected[:, 0].min())
        assert np.isclose(obs_verts[:, 1].max(), ci_obs_expected[:, 1].max())
    finally:
        plt.close(fig)


def test_plot_pred_bands_sm_ols_inputs(simple_df):
    cases = [
        sm.OLS(simple_df["yrs"], simple_df["xrs"]).fit(),
        sm.OLS(simple_df["yrs"], sm.add_constant(simple_df["xrs"])).fit(),
        sm.OLS(simple_df["yrs"], sm.add_constant(simple_df["xrs"], prepend=False)).fit(),
        sm.OLS(simple_df["yrs"].to_numpy(), simple_df["xrs"].to_numpy()).fit(),
    ]
    for lmres in cases:
        fig, ax = plt.subplots()
        try:
            ret = plot_pred_bands(lmres, ax=ax, ci_mean=True, ci_obs=True)
            assert ret is ax
            assert len(ax.collections) == 2
        finally:
            plt.close(fig)


@pytest.mark.parametrize("fn", [plot_reg, plot_pred_bands])
def test_simple_reg_plots_reject_non_simple_models(simple_df, fn):
    invalid_models = [
        smf.ols("yrs ~ 1 + xrs + x2", data=simple_df).fit(),
        smf.ols("yrs ~ 0 + xrs + x2", data=simple_df).fit(),
        smf.ols("yrs ~ 1", data=simple_df).fit(),
        sm.OLS(simple_df["yrs"], np.ones(len(simple_df))).fit(),
    ]
    for lmres in invalid_models:
        fig, ax = plt.subplots()
        try:
            with pytest.raises(ValueError):
                fn(lmres, ax=ax)
        finally:
            plt.close(fig)
