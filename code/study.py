"""Данные, модели и общие процедуры для анализа зарплатного проекта."""
from pathlib import Path
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
STATUS = {"non_salary_stable": "Не получали зарплату", "switched_to_salary": "Начали получать",
          "switched_from_salary": "Перестали получать", "salary_stable": "Продолжили получать"}
LOGS = ["session_cnt", "spend", "inflow", "grocery", "cafe", "online",
        "sbp_inflow", "sbp_outflow", "kk_balance", "ns_dep_balance"]


def load():
    """Восстанавливаем бинарные флаги из кодов notebooks/salaries_cleaning.ipynb."""
    df = pd.read_csv(ROOT / "clear_selarie.csv")
    if not df.client_id.is_unique or df.isna().any().any():
        raise ValueError("Проверьте пропуски и повторы клиентов.")
    if not df.salary_group.isin(STATUS).all():
        raise ValueError("Неизвестный зарплатный статус.")
    for key in ["ns", "dep", "kk", "dk"]:
        t = df[key + "_transition"]
        stable = key + "_stable"
        if not t.isin([stable, "non_" + stable, "closed_" + key, "opened_" + key]).all():
            raise ValueError(f"Неизвестный переход для {key}")
        df["active_" + key] = t.isin([stable, "closed_" + key])
        df["active_" + key + "_after"] = t.isin([stable, "opened_" + key])
    df["saving"] = df.active_ns | df.active_dep
    df["saving_after"] = df.active_ns_after | df.active_dep_after
    return df


def sample(df, sessions=20):
    d = df.loc[(df.salary_group == "switched_from_salary") &
               (df.session_cnt_before >= sessions) & (df.spend_before > 0)].copy()
    d["spend_ratio"] = d.spend_after / d.spend_before
    d["session_ratio"] = d.session_cnt_after / d.session_cnt_before
    d["pay"] = d.spend_ratio > .5
    d["visit"] = d.session_ratio > .5
    d["both"] = d.pay & d.visit
    return d.reset_index(drop=True)


def design(d, full=False):
    """Матрица предикторов. Базовые категории — младший возраст в выборке и Москва."""
    flags = ["active_ns", "active_dep", "active_kk"] if full else ["saving", "active_kk"]
    X = d[flags].astype(float)
    X.insert(0, "const", 1.)
    for key in (LOGS if full else LOGS[:3]):
        v = d[key + "_before"]
        X["ln_" + key] = np.sign(v) * np.log1p(v.abs())
    if full:
        X["active_dk"] = d.active_dk
        X["cnt_products"] = d.cnt_products_before
    age = pd.get_dummies(d.age_group, prefix="age", drop_first=True)
    X = X.join(age)
    if full:
        counts = d.region.value_counts()
        region_levels = counts[counts >= 30].index
        reg = d.region.where(d.region.isin(region_levels), "Прочие регионы")
        X = X.join(pd.get_dummies(reg).drop(columns="Москва", errors="ignore"))
    return X.astype(float)


def newton(X, y, weights=1., start=None):
    """Максимизация взвешенного логарифма правдоподобия."""
    b = np.zeros(X.shape[1]) if start is None else start.copy()
    for _ in range(50):
        p = expit(X @ b)
        H = X.T @ ((weights * p * (1 - p))[:, None] * X)
        score = X.T @ (weights * (y - p))
        if np.max(np.abs(score)) < 1e-7:
            return b
        try:
            step = np.linalg.solve(H, score)
        except np.linalg.LinAlgError:
            # В бутстрепе может отсутствовать отдельная возрастная категория.
            step = np.linalg.lstsq(H, score, rcond=None)[0]
        b += step
    raise RuntimeError("Нет сходимости логистической регрессии")


@dataclass
class Model:
    X: pd.DataFrame
    beta: pd.Series
    cov: np.ndarray

    def summary(self):
        se = np.sqrt(np.diag(self.cov))
        z = self.beta / se
        return pd.DataFrame(dict(beta=self.beta, se=se, z=z, p=2*norm.sf(abs(z)),
                                 low=self.beta-1.96*se, high=self.beta+1.96*se))

    def predict(self, **values):
        return expit(self.X.assign(**values).to_numpy() @ self.beta.to_numpy())


def fit(X, outcome):
    """Логит и обычная ковариационная матрица по наблюдаемой информации."""
    x = np.ascontiguousarray(X, dtype=float)
    b = newton(x, np.asarray(outcome, dtype=float))
    p = expit(x @ b)
    cov = np.linalg.inv(x.T @ ((p * (1-p))[:, None] * x))
    return Model(X, pd.Series(b, index=X.columns), cov)


def forecasts(model):
    """Оба сценария рассчитаны для одних и тех же клиентов."""
    p0 = 100 * model.predict(saving=0).mean()
    p1 = 100 * model.predict(saving=1).mean()
    return p0, p1, p1-p0


def bootstrap(d, B=10_000, seed=42):
    """Отбор клиентов с возвращением. Кратности эквивалентны повторению строк."""
    rng = np.random.default_rng(seed)
    X = design(d)
    j = X.columns.get_loc("saving")
    x = np.ascontiguousarray(X, dtype=float)
    y = d.both.to_numpy(float)
    start = newton(x, y)
    n = len(y)
    gaps = np.empty(B)
    for i in range(B):
        w = np.bincount(rng.integers(n, size=n), minlength=n)
        b = newton(x, y, w, start)
        eta0 = x @ b - x[:, j]*b[j]
        gaps[i] = 100 * (w @ (expit(eta0+b[j]) - expit(eta0))) / n
    return np.quantile(gaps, [.025, .975])
