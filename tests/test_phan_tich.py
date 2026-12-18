"""Kiem thu rut gon cho src/co_cau_dien_gdp/phan_tich.py (chay offline)."""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal

THU_MUC_GOC = Path(__file__).resolve().parents[1]
THU_MUC_SRC = THU_MUC_GOC / "src"
if str(THU_MUC_SRC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_SRC))

from co_cau_dien_gdp.cau_hinh import CauHinhError, QuanLyCauHinh
from co_cau_dien_gdp.lam_sach import (
    BoLamSachEmberNam,
    BoLamSachEmberThang,
    BoLamSachWorldBank,
)
from co_cau_dien_gdp.lop_co_so import (
    LoiDinhDangDuLieu,
    LoiDuLieuRong,
    LoiThieuCot,
)
from co_cau_dien_gdp.phan_tich import (
    TongHopDienGdp,
    chia_phan_tram,
    tai_cau_hinh,
    tinh_tong,
    tong_hop,
    tra_loi_cau_hoi,
)

TEP_CAU_HINH = THU_MUC_GOC / "cau_hinh.yaml"


def _doc_cau_hinh_goc() -> dict[str, Any]:
    return copy.deepcopy(QuanLyCauHinh(TEP_CAU_HINH).du_lieu)


def tao_pt(
    df_monthly: pd.DataFrame | None = None,
    df_yearly: pd.DataFrame | None = None,
    df_world_bank: pd.DataFrame | None = None,
    config: QuanLyCauHinh | dict[str, Any] | str | Path | None = None,
) -> TongHopDienGdp:
    cfg = _doc_cau_hinh_goc() if config is None else config
    return TongHopDienGdp(df_monthly, df_yearly, df_world_bank, config=cfg)


def tao_df_thang(
    iso: str = "VNM",
    ten: str = "Vietnam",
    nam: int = 2020,
    thang: Any = range(1, 13),
    **nguon: Any,
) -> pd.DataFrame:
    ds_thang = list(thang)
    du_lieu: dict[str, Any] = {
        "Country": ten,
        "ISO 3 code": iso,
        "Date": [f"{nam}-{m:02d}-01" for m in ds_thang],
    }
    for ten_cot, gia_tri in nguon.items():
        du_lieu[ten_cot.replace("_", " ")] = gia_tri
    return pd.DataFrame(du_lieu)


def tao_df_dai(thang: Any = range(1, 13)) -> pd.DataFrame:
    dong = []
    for m in thang:
        ngay = f"2020-{m:02d}-01"
        for nguon, gia_tri, la_tong in [
            ("Hydro", 1.0, False),
            ("Onshore wind", 0.5, False),
            ("Offshore wind", 0.5, False),
            ("Hard coal", 2.0, True),
            ("Fossil", 99.0, True),
            ("Net imports", -3.0, False),
        ]:
            dong.append(("Vietnam", "vnm", ngay, nguon, la_tong, gia_tri))
    return pd.DataFrame(
        dong,
        columns=["country", "iso3", "date", "source", "is_aggregated_source", "generation_twh"],
    )


def tao_df_nam(**cot: list[Any]) -> pd.DataFrame:
    n = len(next(iter(cot.values())))
    du_lieu: dict[str, Any] = {"ISO 3 code": [f"C{i}" for i in range(n)], "Year": [2020] * n}
    du_lieu.update({k.replace("_", " "): v for k, v in cot.items()})
    return pd.DataFrame(du_lieu)


def lay(df: pd.DataFrame, cot_iso: str, iso: str, cot: str, **dieu_kien: Any) -> Any:
    mask = df[cot_iso] == iso
    for k, v in dieu_kien.items():
        mask &= df[k] == v
    kq = df.loc[mask, cot]
    assert len(kq) == 1, f"Mong doi dung 1 dong, nhan {len(kq)}"
    return kq.iloc[0]


@pytest.fixture
def ember() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ISO 3 code": ["VNM", "VNM", "LAO", "KHM"],
            "Year": [2019, 2020, 2020, 2020],
            "Total Generation": [100.0, 110.0, 20.0, 30.0],
            "Renewable Share": [40.0, 45.0, 90.0, 10.0],
        }
    )


@pytest.fixture
def world_bank() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "countryiso3code": ["VNM", "VNM", "LAO", "THA"],
            "date": ["2019", "2020", "2020", "2020"],
            "NY.GDP.PCAP.PP.KD": [10.0, 11.0, 5.0, 99.0],
        }
    )


# ===========================================================================
# 1. Ham tien ich va cau hinh
# ===========================================================================
class TestTienIch:
    """Kiem thu ham tinh_tong, chia_phan_tram va kiem tra loi cau hinh."""

    def test_tinh_tong_va_chia_phan_tram_ca_bien(self) -> None:
        df = pd.DataFrame({"a": [1.0, np.nan, np.nan], "b": [2.0, 3.0, np.nan]})
        tong = tinh_tong(df, ["a", "b"])
        assert tong.iloc[0] == 3.0 and tong.iloc[1] == 3.0 and np.isnan(tong.iloc[2])

        tu = pd.Series([1.0, 1.0, np.nan, 0.0, 1.0])
        mau = pd.Series([4.0, 0.0, 4.0, 4.0, -2.0])
        pt = chia_phan_tram(tu, mau)
        assert pt.iloc[0] == 25.0 and pt.iloc[3] == 0.0
        assert np.isnan(pt.iloc[1]) and np.isnan(pt.iloc[2]) and np.isnan(pt.iloc[4])

    def test_tai_cau_hinh_loi_va_config_thieu(self, tmp_path: Path) -> None:
        with pytest.raises(CauHinhError):
            tai_cau_hinh(tmp_path / "khong_ton_tai.yaml")

        with pytest.raises(LoiDinhDangDuLieu):
            TongHopDienGdp(None, None, None, config={})

        cfg_thieu = _doc_cau_hinh_goc()
        del cfg_thieu["phan_tich"]["nguon_hat_nhan"]
        with pytest.raises(LoiDinhDangDuLieu, match="nguon_hat_nhan"):
            TongHopDienGdp(None, None, None, config=cfg_thieu)


# ===========================================================================
# 2. tong_hop_theo_nam
# ===========================================================================
class TestTongHopTheoNam:
    """Kiem thu tong_hop_theo_nam (luong chinh, thieu du lieu, loi bien)."""

    def test_nam_luong_chinh_va_dang_dai(self) -> None:
        vn = tao_df_thang(" vnm ", "  Vietnam ", 2020, Hydro=1.0, Wind=2.0, Coal=3.0)
        vn_2021 = tao_df_thang("VNM", "Vietnam", 2021, thang=range(1, 7), Hydro=1.0, Wind=0.0, Coal=1.0)
        lao = tao_df_thang("LAO", "Laos", 2020, Hydro=0.5, Wind=0.0, Coal=0.0)
        df = pd.concat([vn, vn_2021, lao], ignore_index=True)
        ban_sao = df.copy(deep=True)

        kq = tao_pt(df).tong_hop_theo_nam()
        assert_frame_equal(df, ban_sao)
        assert len(kq) == 3
        assert set(kq.columns) == {"Country", "ISO 3 code", "Year", "Hydro", "Wind", "Coal"}
        assert lay(kq, "ISO 3 code", "VNM", "Country", Year=2020) == "Vietnam"
        assert lay(kq, "ISO 3 code", "VNM", "Hydro", Year=2020) == pytest.approx(12.0)
        assert lay(kq, "ISO 3 code", "VNM", "Wind", Year=2020) == pytest.approx(24.0)
        assert lay(kq, "ISO 3 code", "VNM", "Coal", Year=2020) == pytest.approx(36.0)
        assert lay(kq, "ISO 3 code", "VNM", "Hydro", Year=2021) == pytest.approx(6.0)
        assert lay(kq, "ISO 3 code", "LAO", "Hydro", Year=2020) == pytest.approx(6.0)

        # Dang dai: gop Onshore/Offshore -> wind, giu Hard coal, bo Fossil & Net imports
        kq_dai = tao_pt().tong_hop_theo_nam(tao_df_dai())
        assert len(kq_dai) == 1 and kq_dai.loc[0, "iso3"] == "VNM"
        assert kq_dai.loc[0, "hydro"] == pytest.approx(12.0)
        assert kq_dai.loc[0, "wind"] == pytest.approx(12.0)
        assert kq_dai.loc[0, "coal"] == pytest.approx(24.0)
        assert "fossil" not in kq_dai.columns and "net_imports" not in kq_dai.columns

    def test_nam_thieu_thang_thieu_nam_va_gia_tri_chu(self) -> None:
        hydro = [1.0] * 12
        hydro[0] = hydro[1] = np.nan
        kq = tao_pt(tao_df_thang(Hydro=hydro, Wind=np.nan)).tong_hop_theo_nam()
        assert kq.loc[0, "Hydro"] == pytest.approx(10.0)
        assert np.isnan(kq.loc[0, "Wind"])

        df_chu = tao_df_dai()
        df_chu["generation_twh"] = df_chu["generation_twh"].astype(object)
        df_chu.loc[(df_chu["source"] == "Hydro") & (df_chu["date"] == "2020-01-01"), "generation_twh"] = "abc"
        assert tao_pt(df_chu).tong_hop_theo_nam().loc[0, "hydro"] == pytest.approx(11.0)

    def test_nam_ca_bien_loi(self) -> None:
        df_ngay = tao_df_thang(thang=[1, 2], Hydro=1.0)
        df_ngay.loc[1, "Date"] = "khong-phai-ngay"
        with pytest.raises(LoiDinhDangDuLieu, match="ngay thang khong hop le"):
            tao_pt(df_ngay).tong_hop_theo_nam()

        with pytest.raises(LoiDinhDangDuLieu, match="trung khoa"):
            tao_pt(tao_df_thang(thang=[1, 1], Hydro=1.0)).tong_hop_theo_nam()

        with pytest.raises(LoiThieuCot, match="ngay"):
            tao_pt(tao_df_thang(Hydro=1.0).drop(columns=["Date"])).tong_hop_theo_nam()

        with pytest.raises(LoiThieuCot, match="ISO3"):
            tao_pt(tao_df_thang(Hydro=1.0).drop(columns=["ISO 3 code"])).tong_hop_theo_nam()

        with pytest.raises(LoiThieuCot, match="san luong"):
            tao_pt(tao_df_thang().loc[:, ["Country", "ISO 3 code", "Date"]]).tong_hop_theo_nam()

        for df_rong in (None, pd.DataFrame()):
            with pytest.raises(LoiDuLieuRong, match="rong"):
                tao_pt(df_rong).tong_hop_theo_nam()


# ===========================================================================
# 3. tong_hop_theo_mua
# ===========================================================================
class TestTongHopTheoMua:
    """Kiem thu tong_hop_theo_mua (luong chinh, thieu thang, loi cau hinh)."""

    def test_mua_luong_chinh_va_day_du(self) -> None:
        cfg = _doc_cau_hinh_goc()
        for thang in (12, 3, 6, 9):
            kq_m = tao_pt(tao_df_thang(thang=[thang], Hydro=1.0), config=cfg).tong_hop_theo_mua()
            assert kq_m.loc[0, "Season"] == cfg["phan_tich"]["mua"][str(thang)]

        df = tao_df_thang(Hydro=[float(m) for m in range(1, 13)])
        ban_sao = df.copy(deep=True)
        kq = tao_pt(df).tong_hop_theo_mua()
        assert_frame_equal(df, ban_sao)
        assert len(kq) == 4 and kq["mua_day_du"].all()
        assert (kq["so_thang_co_du_lieu"] == 3).all() and (kq["so_thang_ky_vong"] == 3).all()
        assert lay(kq, "ISO 3 code", "VNM", "Hydro", Season="Winter") == pytest.approx(15.0)
        assert lay(kq, "ISO 3 code", "VNM", "Hydro", Season="Spring") == pytest.approx(12.0)
        assert lay(kq, "ISO 3 code", "VNM", "Hydro", Season="Summer") == pytest.approx(21.0)
        assert lay(kq, "ISO 3 code", "VNM", "Hydro", Season="Autumn") == pytest.approx(30.0)
        assert not kq.duplicated(subset=["ISO 3 code", "Year", "Season"]).any()

    def test_mua_thieu_thang_va_ranh_gioi_nam(self) -> None:
        df_thieu = tao_df_thang(thang=[m for m in range(1, 13) if m != 2], Hydro=1.0)
        kq_thieu = tao_pt(df_thieu).tong_hop_theo_mua()
        winter = kq_thieu[kq_thieu["Season"] == "Winter"].iloc[0]
        assert winter["so_thang_co_du_lieu"] == 2 and not winter["mua_day_du"]
        assert winter["Hydro"] == pytest.approx(2.0)
        assert kq_thieu[kq_thieu["Season"] != "Winter"]["mua_day_du"].all()

        df_bien_nam = pd.concat(
            [tao_df_thang(nam=2020, thang=[12], Hydro=5.0), tao_df_thang(nam=2021, thang=[1], Hydro=7.0)],
            ignore_index=True,
        )
        kq_bien = tao_pt(df_bien_nam).tong_hop_theo_mua()
        assert len(kq_bien) == 2 and not kq_bien["mua_day_du"].any()
        assert lay(kq_bien, "ISO 3 code", "VNM", "Hydro", Year=2020, Season="Winter") == pytest.approx(5.0)
        assert lay(kq_bien, "ISO 3 code", "VNM", "Hydro", Year=2021, Season="Winter") == pytest.approx(7.0)

        hydro = [np.nan] + [1.0] * 11
        w_nan = tao_pt(tao_df_thang(Hydro=hydro)).tong_hop_theo_mua()
        dong_w = w_nan[w_nan["Season"] == "Winter"].iloc[0]
        assert dong_w["Hydro"] == pytest.approx(2.0) and dong_w["so_thang_co_du_lieu"] == 3

    def test_mua_ca_bien_loi(self) -> None:
        cfg_thieu = _doc_cau_hinh_goc()
        cfg_thieu["phan_tich"]["mua"] = {"1": "Winter", "2": "Winter"}
        with pytest.raises(LoiDinhDangDuLieu, match="chua duoc dinh nghia"):
            tao_pt(tao_df_thang(Hydro=1.0), config=cfg_thieu).tong_hop_theo_mua()

        pt = tao_pt(tao_df_thang(Hydro=1.0))
        pt.quy_uoc_mua = {}
        with pytest.raises(LoiDinhDangDuLieu, match="chua duoc cau hinh"):
            pt.tong_hop_theo_mua()

        with pytest.raises(LoiDinhDangDuLieu, match="trung khoa"):
            tao_pt(tao_df_thang(thang=[1, 1], Hydro=1.0)).tong_hop_theo_mua()


# ===========================================================================
# 4. tinh_ty_trong
# ===========================================================================
class TestTinhTyTrong:
    """Kiem thu tinh_ty_trong (luong chinh, chuan hoa, thieu/mau 0 va loi)."""

    def test_ty_trong_luong_chinh_va_chuan_hoa(self) -> None:
        df = tao_df_nam(hydro=[20.0], wind=[10.0], solar=[10.0], coal=[50.0], gas=[10.0])
        ban_sao = df.copy(deep=True)
        kq = tao_pt(df_yearly=df).tinh_ty_trong()
        assert_frame_equal(df, ban_sao)
        assert_frame_equal(kq[df.columns], df)
        assert kq.loc[0, "Total Generation"] == pytest.approx(100.0)
        assert kq.loc[0, "Renewable Share"] == pytest.approx(40.0)
        assert kq.loc[0, "Fossil Share"] == pytest.approx(60.0)
        assert kq.loc[0, "Hydro Share"] == pytest.approx(20.0)
        assert kq.loc[0, "Wind Share"] == pytest.approx(10.0)
        assert kq.loc[0, "Solar Share"] == pytest.approx(10.0)
        assert kq.loc[0, "Renewable Share"] + kq.loc[0, "Fossil Share"] == pytest.approx(100.0)

        # Du 5 nguon tai tao va 3 nguon hoa thach
        for cot in ("hydro", "wind", "solar", "bioenergy", "other_renewables"):
            r = tao_pt().tinh_ty_trong(tao_df_nam(**{cot: [30.0], "coal": [70.0]}))
            assert r.loc[0, "Renewable Generation"] == pytest.approx(30.0)
        for cot in ("coal", "gas", "other_fossil"):
            r = tao_pt().tinh_ty_trong(tao_df_nam(**{cot: [70.0], "hydro": [30.0]}))
            assert r.loc[0, "Fossil Share"] == pytest.approx(70.0)

        # Hat nhan vao mau so; bo net_imports & cot la; chuan hoa Onshore/Offshore & hau to
        df_nuc = tao_df_nam(hydro=[10.0], coal=[10.0], nuclear=[80.0], net_imports=[50.0], foo=[99.0])
        kq_nuc = tao_pt().tinh_ty_trong(df_nuc)
        assert kq_nuc.loc[0, "Total Generation"] == pytest.approx(100.0)
        assert kq_nuc.loc[0, "Renewable Share"] == pytest.approx(10.0)

        kq_gop = tao_pt().tinh_ty_trong(tao_df_nam(Onshore_wind=[5.0], Offshore_wind=[5.0], hydro=[90.0]))
        assert kq_gop.loc[0, "Wind Share"] == pytest.approx(10.0)
        assert tao_pt().tinh_ty_trong(tao_df_nam(Hydro_Generation=[30.0], Coal_Generation=[70.0])).loc[0, "Renewable Share"] == pytest.approx(30.0)

        # Khong cong trung cot tong hop co san
        df_th = tao_df_nam(hydro=[20.0], wind=[10.0], coal=[70.0])
        df_th["Renewable Generation"] = df_th["Renewables Generation"] = 999.0
        df_th["Fossil Generation"] = df_th["Total Generation"] = 999.0
        kq_th = tao_pt().tinh_ty_trong(df_th)
        assert kq_th.loc[0, "Total Generation"] == pytest.approx(100.0)
        assert kq_th.loc[0, "Renewable Share"] == pytest.approx(30.0)

        # Moi ty trong hop le nam trong [0, 100]
        kq_range = tao_pt().tinh_ty_trong(
            tao_df_nam(hydro=[0.0, 50.0, 100.0], wind=[0.0, 25.0, 0.0], solar=[0.0, 0.0, 0.0], coal=[10.0, 25.0, 0.0])
        )
        for c in (col for col in kq_range.columns if col.endswith("Share")):
            v = kq_range[c].dropna()
            assert ((v >= 0) & (v <= 100)).all(), c

    def test_ty_trong_thieu_va_mau_so_khong(self) -> None:
        kq_0 = tao_pt().tinh_ty_trong(tao_df_nam(hydro=[0.0], wind=[0.0], coal=[0.0]))
        assert kq_0.loc[0, "Total Generation"] == 0.0
        assert np.isnan(kq_0.loc[0, "Renewable Share"]) and np.isnan(kq_0.loc[0, "Fossil Share"])
        assert not np.isinf(kq_0.select_dtypes("number").to_numpy()).any()

        kq_all_na = tao_pt().tinh_ty_trong(tao_df_nam(hydro=[np.nan], wind=[np.nan], coal=[np.nan]))
        assert np.isnan(kq_all_na.loc[0, "Total Generation"]) and np.isnan(kq_all_na.loc[0, "Renewable Share"])

        kq_part = tao_pt().tinh_ty_trong(tao_df_nam(hydro=[np.nan], wind=[10.0], coal=[30.0]))
        assert kq_part.loc[0, "Renewable Share"] == pytest.approx(25.0) and np.isnan(kq_part.loc[0, "Hydro Share"])

        kq_re = tao_pt().tinh_ty_trong(tao_df_nam(hydro=[10.0], wind=[10.0]))
        assert kq_re.loc[0, "Renewable Share"] == pytest.approx(100.0) and np.isnan(kq_re.loc[0, "Fossil Share"])

        assert tao_pt().tinh_ty_trong(tao_df_nam(hydro=["abc"], wind=[10.0], coal=[10.0])).loc[0, "Total Generation"] == pytest.approx(20.0)

    def test_ty_trong_ca_bien_loi(self) -> None:
        with pytest.raises(LoiThieuCot, match="san luong"):
            tao_pt().tinh_ty_trong(pd.DataFrame({"ISO 3 code": ["VNM"], "Year": [2020], "foo": [1.0]}))

        for df_rong in (None, pd.DataFrame()):
            with pytest.raises(LoiDuLieuRong, match="rong"):
                tao_pt().tinh_ty_trong(df_rong)


# ===========================================================================
# 5. hop_nhat_gdp
# ===========================================================================
class TestHopNhatGdp:
    """Kiem thu hop_nhat_gdp (left join, khong khop/thieu, loi bien)."""

    def test_ghep_gdp_luong_chinh_va_tier(
        self, ember: pd.DataFrame, world_bank: pd.DataFrame
    ) -> None:
        em_goc, wb_goc = ember.copy(deep=True), world_bank.copy(deep=True)
        kq = tao_pt(df_yearly=ember, df_world_bank=world_bank).hop_nhat_gdp()
        assert_frame_equal(ember, em_goc)
        assert_frame_equal(world_bank, wb_goc)
        assert len(kq) == len(ember)
        assert_frame_equal(kq[ember.columns], ember)
        assert set(kq.columns) == set(ember.columns) | {"NY.GDP.PCAP.PP.KD"}
        assert lay(kq, "ISO 3 code", "VNM", "NY.GDP.PCAP.PP.KD", Year=2019) == 10.0
        assert lay(kq, "ISO 3 code", "VNM", "NY.GDP.PCAP.PP.KD", Year=2020) == 11.0
        assert lay(kq, "ISO 3 code", "LAO", "NY.GDP.PCAP.PP.KD", Year=2020) == 5.0

        wb_tier = world_bank.rename(columns={"NY.GDP.PCAP.PP.KD": "gdp_per_capita_ppp_2021"}).copy()
        wb_tier["gdp_tier"] = ["Q2_trung_binh_thap", "Q2_trung_binh_thap", "Q1_thap", "Q4_cao"]
        kq_tier = tao_pt().hop_nhat_gdp(ember, wb_tier)
        assert lay(kq_tier, "ISO 3 code", "VNM", "gdp_tier", Year=2020) == "Q2_trung_binh_thap"
        assert pd.isna(lay(kq_tier, "ISO 3 code", "KHM", "gdp_tier", Year=2020))

        em_norm = ember.copy()
        em_norm["ISO 3 code"] = [" vnm", "VNM ", "lao", "khm"]
        wb_val = world_bank.rename(columns={"NY.GDP.PCAP.PP.KD": "value"}).copy()
        wb_val["date"] = wb_val["date"].astype(int)
        kq_norm = tao_pt().hop_nhat_gdp(em_norm, wb_val)
        assert kq_norm["NY.GDP.PCAP.PP.KD"].notna().sum() == 3

    def test_ghep_gdp_khong_khop_va_thieu(
        self, ember: pd.DataFrame, world_bank: pd.DataFrame
    ) -> None:
        kq = tao_pt().hop_nhat_gdp(ember, world_bank)
        assert len(kq[kq["ISO 3 code"] == "KHM"]) == 1
        assert np.isnan(lay(kq, "ISO 3 code", "KHM", "NY.GDP.PCAP.PP.KD", Year=2020))
        assert "THA" not in set(kq["ISO 3 code"])

        wb_nam = world_bank.copy()
        wb_nam.loc[wb_nam["countryiso3code"] == "LAO", "date"] = "2018"
        assert np.isnan(lay(tao_pt().hop_nhat_gdp(ember, wb_nam), "ISO 3 code", "LAO", "NY.GDP.PCAP.PP.KD", Year=2020))

        wb_nan = world_bank.copy()
        wb_nan.loc[wb_nan["countryiso3code"] == "LAO", "NY.GDP.PCAP.PP.KD"] = None
        assert np.isnan(lay(tao_pt().hop_nhat_gdp(ember, wb_nan), "ISO 3 code", "LAO", "NY.GDP.PCAP.PP.KD", Year=2020))

        wb_chu = world_bank.copy()
        wb_chu["NY.GDP.PCAP.PP.KD"] = wb_chu["NY.GDP.PCAP.PP.KD"].astype(object)
        wb_chu.loc[wb_chu["countryiso3code"] == "LAO", "NY.GDP.PCAP.PP.KD"] = "n/a"
        assert np.isnan(lay(tao_pt().hop_nhat_gdp(ember, wb_chu), "ISO 3 code", "LAO", "NY.GDP.PCAP.PP.KD", Year=2020))

    def test_ghep_gdp_ca_bien_loi(
        self, ember: pd.DataFrame, world_bank: pd.DataFrame
    ) -> None:
        with pytest.raises(LoiDinhDangDuLieu, match="Ember.*trung"):
            tao_pt().hop_nhat_gdp(pd.concat([ember, ember.iloc[[0]]], ignore_index=True), world_bank)

        with pytest.raises(LoiDinhDangDuLieu, match="World Bank.*trung"):
            tao_pt().hop_nhat_gdp(ember, pd.concat([world_bank, world_bank.iloc[[0]]], ignore_index=True))

        em_trung_hoa = ember.copy()
        em_trung_hoa.loc[0, "ISO 3 code"] = "vnm"
        em_trung_hoa.loc[1, "ISO 3 code"] = "VNM "
        em_trung_hoa.loc[1, "Year"] = 2019
        with pytest.raises(LoiDinhDangDuLieu, match="trung"):
            tao_pt().hop_nhat_gdp(em_trung_hoa, world_bank)

        em_nam_sai = ember.copy()
        em_nam_sai["Year"] = em_nam_sai["Year"].astype(object)
        em_nam_sai.loc[0, "Year"] = "khong ro"
        with pytest.raises(LoiDinhDangDuLieu, match="Ember.*khong hop le"):
            tao_pt().hop_nhat_gdp(em_nam_sai, world_bank)

        wb_nam_sai = world_bank.copy()
        wb_nam_sai.loc[0, "date"] = "n/a"
        with pytest.raises(LoiDinhDangDuLieu, match="World Bank.*khong hop le"):
            tao_pt().hop_nhat_gdp(ember, wb_nam_sai)

        with pytest.raises(LoiThieuCot, match="GDP"):
            tao_pt().hop_nhat_gdp(ember, world_bank.drop(columns=["NY.GDP.PCAP.PP.KD"]))
        with pytest.raises(LoiThieuCot, match="ISO3"):
            tao_pt().hop_nhat_gdp(ember, world_bank.drop(columns=["countryiso3code"]))
        with pytest.raises(LoiThieuCot, match="Year"):
            tao_pt().hop_nhat_gdp(ember.drop(columns=["Year"]), world_bank)

        with pytest.raises(LoiDuLieuRong, match="Ember.*rong"):
            tao_pt().hop_nhat_gdp(pd.DataFrame(), world_bank)
        with pytest.raises(LoiDuLieuRong, match="World Bank.*rong"):
            tao_pt().hop_nhat_gdp(ember, pd.DataFrame())
        with pytest.raises(LoiDuLieuRong, match="rong"):
            tao_pt().hop_nhat_gdp()


# ===========================================================================
# 6. Quy trinh day du va tich hop voi lam_sach.py
# ===========================================================================
class TestTongHopToanBo:
    """Kiem thu quy trinh day du tong_hop() va tich hop dau ra lam_sach.py."""

    def test_tong_hop_toan_bo_thang_nam_dang_dai(self) -> None:
        wb = pd.DataFrame({"countryiso3code": ["VNM", "LAO"], "date": ["2020", "2020"], "value": [10500.0, 8000.0]})
        df_thang = pd.concat(
            [
                tao_df_thang("VNM", "Vietnam", 2020, Hydro=1.0, Solar=1.0, Coal=2.0),
                tao_df_thang("KHM", "Cambodia", 2020, Hydro=1.0, Solar=0.0, Coal=3.0),
            ],
            ignore_index=True,
        )
        kq_thang = tao_pt(df_monthly=df_thang, df_world_bank=wb).tong_hop()
        assert len(kq_thang) == 2
        assert lay(kq_thang, "ISO 3 code", "VNM", "Total Generation") == pytest.approx(48.0)
        assert lay(kq_thang, "ISO 3 code", "VNM", "Renewable Share") == pytest.approx(50.0)
        assert lay(kq_thang, "ISO 3 code", "VNM", "NY.GDP.PCAP.PP.KD") == 10500.0
        assert np.isnan(lay(kq_thang, "ISO 3 code", "KHM", "NY.GDP.PCAP.PP.KD"))

        df_nam = pd.DataFrame({"ISO 3 code": ["LAO"], "Year": [2020], "hydro": [90.0], "coal": [10.0]})
        kq_nam = tao_pt(df_yearly=df_nam, df_world_bank=wb).tong_hop(tu_du_lieu_thang=False)
        assert len(kq_nam) == 1 and kq_nam.loc[0, "Renewable Share"] == pytest.approx(90.0)

        wb_1 = pd.DataFrame({"countryiso3code": ["VNM"], "date": ["2020"], "value": [1.0]})
        kq_dai = tao_pt(df_monthly=tao_df_dai(), df_world_bank=wb_1).tong_hop()
        assert kq_dai.loc[0, "Renewable Share"] == pytest.approx(50.0)
        assert kq_dai.loc[0, "Wind Share"] == pytest.approx(25.0)

    def test_tich_hop_truc_tiep_dau_ra_lam_sach(self) -> None:
        ql = QuanLyCauHinh(TEP_CAU_HINH)
        df_nam_tho = pd.DataFrame(
            [
                {"Area": "France", "ISO 3 code": "FRA", "Year": 2024, "Area type": "Country or economy", "Electricity source": "Nuclear", "Is aggregated source": False, "Generation (TWh)": 350.0},
                {"Area": "France", "ISO 3 code": "FRA", "Year": 2024, "Area type": "Country or economy", "Electricity source": "Hydro", "Is aggregated source": False, "Generation (TWh)": 60.0},
                {"Area": "France", "ISO 3 code": "FRA", "Year": 2024, "Area type": "Country or economy", "Electricity source": "Gas", "Is aggregated source": False, "Generation (TWh)": 20.0},
                {"Area": "France", "ISO 3 code": "FRA", "Year": 2024, "Area type": "Country or economy", "Electricity source": "Net imports", "Is aggregated source": False, "Generation (TWh)": -80.0},
            ]
        )
        df_thang_tho = pd.DataFrame(
            [
                {"Area": "France", "ISO 3 code": "FRA", "Date": "2024-07-01", "Area type": "Country or economy", "Electricity source": "Solar", "Is aggregated source": False, "Generation (TWh)": 5.0},
                {"Area": "France", "ISO 3 code": "FRA", "Date": "2024-07-01", "Area type": "Country or economy", "Electricity source": "Nuclear", "Is aggregated source": False, "Generation (TWh)": 20.0},
            ]
        )
        df_wb_tho = pd.DataFrame(
            [
                {"countryiso3code": "FRA", "country_name": "France", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": 2024, "value": 55000.0},
                {"countryiso3code": "DEU", "country_name": "Germany", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": 2024, "value": 60000.0},
                {"countryiso3code": "TUR", "country_name": "Turkiye", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": 2024, "value": 39000.0},
                {"countryiso3code": "VNM", "country_name": "Vietnam", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": 2024, "value": 15000.0},
            ]
        )
        pt = TongHopDienGdp(
            BoLamSachEmberThang(ql).lam_sach(df_thang_tho),
            BoLamSachEmberNam(ql).lam_sach(df_nam_tho),
            BoLamSachWorldBank(ql).lam_sach(df_wb_tho),
            config=ql,
        )
        kq_nam = pt.tong_hop(tu_du_lieu_thang=False)
        kq_mua = pt.tinh_ty_trong(pt.tong_hop_theo_mua())
        assert len(kq_nam) == 1
        assert kq_nam.loc[0, "Total Generation"] == pytest.approx(430.0)
        assert kq_nam.loc[0, "Renewable Share"] == pytest.approx(60.0 / 430.0 * 100.0)
        assert kq_nam.loc[0, "NY.GDP.PCAP.PP.KD"] == pytest.approx(55000.0)
        assert kq_nam.loc[0, "gdp_tier"] == "Q3_trung_binh_cao"
        assert kq_mua.loc[0, "Season"] == "Summer"
        assert kq_mua.loc[0, "Total Generation"] == pytest.approx(25.0)
        assert kq_mua.loc[0, "Renewable Share"] == pytest.approx(20.0)


# ===========================================================================
# 7. Hai ham cong khai (Muc 5.2) — da sua import dong nhat khong co tien to src.
# ===========================================================================
def _tao_bang_tra_loi_mau() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"country": "A", "iso3": "AAA", "Year": 2000, "hydro": 8.0, "wind": 1.0, "solar": 0.0, "Renewable Generation": 9.0, "Fossil Generation": 1.0, "Total Generation": 10.0, "Renewable Share": 90.0, "Fossil Share": 10.0, "Hydro Share": 80.0, "Wind Share": 10.0, "Solar Share": 0.0, "gdp_tier": "Q1_thap"},
            {"country": "B", "iso3": "BBB", "Year": 2025, "hydro": 10.0, "wind": 50.0, "solar": 10.0, "Renewable Generation": 70.0, "Fossil Generation": 30.0, "Total Generation": 100.0, "Renewable Share": 70.0, "Fossil Share": 30.0, "Hydro Share": 10.0, "Wind Share": 50.0, "Solar Share": 10.0, "gdp_tier": "Q4_cao"},
        ]
    )


def test_tong_hop_truong_hop_thuong() -> None:
    """Truong hop thuong: tong_hop(df, theo) nhom dung va tinh ty trong tong."""
    df = pd.DataFrame(
        {
            "Year": [2024, 2024, 2025],
            "Renewable Generation": [30.0, 20.0, 60.0],
            "Total Generation": [100.0, 100.0, 100.0],
            "Renewable Share": [30.0, 20.0, 60.0],
        }
    )
    kq = tong_hop(df, theo=["Year"])
    assert len(kq) == 2
    assert kq.loc[kq["Year"] == 2024, "so_ban_ghi"].iloc[0] == 2
    assert kq.loc[kq["Year"] == 2024, "ty_trong_tai_tao_tong_pct"].iloc[0] == pytest.approx(25.0)


def test_tong_hop_ca_bien() -> None:
    """Ca bien: tong_hop phat dung ngoai le voi bang rong, theo rong, thieu cot."""
    df = pd.DataFrame({"Year": [2024], "Total Generation": [100.0]})
    with pytest.raises(LoiDuLieuRong):
        tong_hop(pd.DataFrame(), theo=["Year"])
    with pytest.raises(LoiDinhDangDuLieu):
        tong_hop(df, theo=[])
    with pytest.raises(LoiThieuCot):
        tong_hop(df, theo=["KhongTonTai"])


def test_tra_loi_cau_hoi_truong_hop_thuong() -> None:
    """Truong hop thuong: tra_loi_cau_hoi tra du chi so xu huong va nhanh khong co gdp_tier."""
    df = _tao_bang_tra_loi_mau()
    kq = tra_loi_cau_hoi(df)
    assert kq["nam_bat_dau"] == 2000 and kq["nam_ket_thuc"] == 2025
    assert kq["tai_tao_dau_ky_pct"] == pytest.approx(90.0)
    assert kq["tai_tao_cuoi_ky_pct"] == pytest.approx(70.0)

    kq_khong_tier = tra_loi_cau_hoi(df.drop(columns=["gdp_tier"]))
    assert kq_khong_tier["chenh_lech_gdp_trung_vi_pp"] is None
    assert kq_khong_tier["chenh_lech_gdp_cuoi_ky_pp"] is None


def test_tra_loi_cau_hoi_ca_bien() -> None:
    """Ca bien: tra_loi_cau_hoi phat dung ngoai le voi bang rong, thieu cot, cot toan NA."""
    with pytest.raises(LoiDuLieuRong):
        tra_loi_cau_hoi(pd.DataFrame())
    with pytest.raises(LoiThieuCot):
        tra_loi_cau_hoi(pd.DataFrame({"Year": [2024]}))

    df_toan_na = _tao_bang_tra_loi_mau().copy()
    df_toan_na["Renewable Share"] = pd.NA
    with pytest.raises(LoiDinhDangDuLieu):
        tra_loi_cau_hoi(df_toan_na)