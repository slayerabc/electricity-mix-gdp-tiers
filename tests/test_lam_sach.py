"""Bo kiem thu rut gon cho mo-dun lam_sach (Ember Nam, Ember Thang, World Bank)."""

from __future__ import annotations

import copy
import hashlib
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

THU_MUC_GOC = Path(__file__).resolve().parents[1]
THU_MUC_SRC = THU_MUC_GOC / "src"
if str(THU_MUC_SRC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_SRC))

from co_cau_dien_gdp.cau_hinh import QuanLyCauHinh
from co_cau_dien_gdp.lam_sach import (
    BoLamSachEmberNam,
    BoLamSachEmberThang,
    BoLamSachWorldBank,
    chay_lam_sach_ember_thang,
    lam_sach,
    lam_sach_ember_nam,
    lam_sach_ember_thang,
    lam_sach_world_bank,
    thong_ke_lam_sach,
)
from co_cau_dien_gdp.lop_co_so import (
    BoLamSachCoSo,
    LoiDinhDangDuLieu,
    LoiDuLieuRong,
    LoiThieuCot,
)

TEP_CAU_HINH = THU_MUC_GOC / "cau_hinh.yaml"
THU_MUC_MAU = Path(__file__).resolve().parent / "du_lieu_mau"
TEP_YEARLY_MAU = THU_MUC_MAU / "ember_yearly_mau.csv"
TEP_MONTHLY_MAU = THU_MUC_MAU / "ember_monthly_mau.csv"
TEP_WB_MAU = THU_MUC_MAU / "wb_gdp_bo_dem_mau.csv"


@pytest.fixture
def cau_hinh_mau() -> dict:
    """Doc ban sao cau hinh chuan tu cau_hinh.yaml."""
    return copy.deepcopy(QuanLyCauHinh(TEP_CAU_HINH).du_lieu)


@pytest.fixture
def bang_ember_thang_mau() -> pd.DataFrame:
    """Tao DataFrame Ember Monthly tong hop da dang tinh huong kiem thu."""
    return pd.DataFrame(
        [
            {"Area": "  Belgium  ", "ISO 3 code": "bel", "Date": "2020-07-01", "Area type": "Country or economy", "Electricity source": "Onshore wind", "Is aggregated source": False, "Generation (TWh)": "0.30"},
            {"Area": "Belgium", "ISO 3 code": "BEL", "Date": "2020-07-01", "Area type": "Country or economy", "Electricity source": "Offshore wind", "Is aggregated source": False, "Generation (TWh)": 0.20},
            {"Area": "Belgium", "ISO 3 code": "BEL", "Date": "2020-07-01", "Area type": "Country or economy", "Electricity source": "Offshore wind", "Is aggregated source": False, "Generation (TWh)": 0.20},
            {"Area": "Germany", "ISO 3 code": "DEU", "Date": "2021-01-01", "Area type": "Country or economy", "Electricity source": "Hard coal", "Is aggregated source": True, "Generation (TWh)": 12.5},
            {"Area": "Germany", "ISO 3 code": "DEU", "Date": "2021-01-01", "Area type": "Country or economy", "Electricity source": "Total generation", "Is aggregated source": True, "Generation (TWh)": 12.5},
            {"Area": "Europe", "ISO 3 code": "EUR", "Date": "2021-01-01", "Area type": "Region", "Electricity source": "Solar", "Is aggregated source": False, "Generation (TWh)": 100.0},
            {"Area": "Austria", "ISO 3 code": "AUT", "Date": "2022-04-01", "Area type": "Country or economy", "Electricity source": "Net imports", "Is aggregated source": False, "Generation (TWh)": -1.25},
            {"Area": "Austria", "ISO 3 code": "AUT", "Date": "2022-04-01", "Area type": "Country or economy", "Electricity source": "Solar", "Is aggregated source": False, "Generation (TWh)": -0.4},
            {"Area": "Vietnam", "ISO 3 code": "VNM", "Date": "2008-10-01", "Area type": "Country or economy", "Electricity source": "Hydro", "Is aggregated source": False, "Generation (TWh)": 2.1},
            {"Area": "UnknownLand", "ISO 3 code": None, "Date": "2022-05-01", "Area type": "Country or economy", "Electricity source": "Solar", "Is aggregated source": False, "Generation (TWh)": 5.0},
        ]
    )


# -------------------------------------------------------------------
# Phan 1: Ke thua va 2 ham cong khai (Muc 5.2)
# -------------------------------------------------------------------


def test_ke_thua_bo_lam_sach_co_so(cau_hinh_mau: dict) -> None:
    """Ca ba lop lam sach deu ke thua lop truu tuong BoLamSachCoSo."""
    assert issubclass(BoLamSachEmberNam, BoLamSachCoSo)
    assert issubclass(BoLamSachEmberThang, BoLamSachCoSo)
    assert issubclass(BoLamSachWorldBank, BoLamSachCoSo)
    with pytest.raises(TypeError):
        BoLamSachCoSo(cau_hinh_mau)  # type: ignore[abstract]


def test_lam_sach_tu_dong_nhan_dien_ba_nguon(
    monkeypatch: pytest.MonkeyPatch,
    bang_ember_thang_mau: pd.DataFrame,
    cau_hinh_mau: dict,
) -> None:
    """Ham cong khai lam_sach(df) xu ly dung ca 3 nguon, bat bien va tai lap."""
    monkeypatch.chdir(THU_MUC_GOC)
    for df_vao, cot_ky_vong in (
        (pd.read_csv(TEP_YEARLY_MAU), cau_hinh_mau["cot"]["ember_nam_dau_ra"]),
        (bang_ember_thang_mau, cau_hinh_mau["cot"]["ember_thang_dau_ra"]),
        (pd.read_csv(TEP_WB_MAU), cau_hinh_mau["cot"]["world_bank_dau_ra"]),
    ):
        ban_sao = df_vao.copy(deep=True)
        kq_1 = lam_sach(df_vao)
        kq_2 = lam_sach(df_vao)
        pd.testing.assert_frame_equal(df_vao, ban_sao)
        pd.testing.assert_frame_equal(kq_1, kq_2)
        assert list(kq_1.columns) == cot_ky_vong


def test_lam_sach_ca_bien_bat_buoc(
    monkeypatch: pytest.MonkeyPatch,
    bang_ember_thang_mau: pd.DataFrame,
) -> None:
    """Ba ca bien bat buoc cho lam_sach: bang rong, thieu cot, cot toan NA."""
    monkeypatch.chdir(THU_MUC_GOC)
    with pytest.raises(LoiDuLieuRong):
        lam_sach(pd.DataFrame())

    with pytest.raises(LoiThieuCot):
        lam_sach(pd.DataFrame({"CotLa": [1, 2]}))

    df_date_na = bang_ember_thang_mau.copy()
    df_date_na["Date"] = pd.NA
    with pytest.raises(LoiDinhDangDuLieu, match="Date"):
        lam_sach(df_date_na)


def test_thong_ke_lam_sach_bat_bien_tinh_tay(monkeypatch: pytest.MonkeyPatch) -> None:
    """Kiem thu bat bien thong_ke_lam_sach(truoc, sau) tren tap nho tinh tay."""
    monkeypatch.chdir(THU_MUC_GOC)
    df_truoc = pd.DataFrame(
        [
            {"Area": "Austria", "ISO 3 code": "AUT", "Date": "2022-06-01", "Area type": "Country or economy", "Electricity source": "Onshore wind", "Is aggregated source": False, "Generation (TWh)": 1.0},
            {"Area": "Austria", "ISO 3 code": "AUT", "Date": "2022-06-01", "Area type": "Country or economy", "Electricity source": "Onshore wind", "Is aggregated source": False, "Generation (TWh)": 1.0},
            {"Area": "France", "ISO 3 code": "123", "Date": "2022-06-01", "Area type": "Country or economy", "Electricity source": "Solar", "Is aggregated source": False, "Generation (TWh)": 3.0},
            {"Area": "Germany", "ISO 3 code": None, "Date": "2022-06-01", "Area type": "Country or economy", "Electricity source": "Hydro", "Is aggregated source": False, "Generation (TWh)": 4.0},
        ]
    )
    assert thong_ke_lam_sach(df_truoc, lam_sach(df_truoc)) == {
        "gia_tri_thieu": 2,
        "ban_ghi_trung": 1,
        "kieu_sai": 1,
        "danh_muc_chuan_hoa": 1,
    }


def test_thong_ke_lam_sach_bang_sau_rong(
    monkeypatch: pytest.MonkeyPatch,
    bang_ember_thang_mau: pd.DataFrame,
) -> None:
    """Ca bien thong_ke_lam_sach: bang sau rong phat LoiDuLieuRong."""
    monkeypatch.chdir(THU_MUC_GOC)
    with pytest.raises(LoiDuLieuRong):
        thong_ke_lam_sach(bang_ember_thang_mau, pd.DataFrame())


# -------------------------------------------------------------------
# Phan 2: BoLamSachEmberNam
# -------------------------------------------------------------------


def test_ember_nam_luong_chinh_va_nghiep_vu(cau_hinh_mau: dict) -> None:
    """Lam sach Ember Nam: tep mau, hard coal khong trung, net_imports am, doi chieu va bat bien."""
    bo = BoLamSachEmberNam.tu_tep_cau_hinh(TEP_CAU_HINH)
    df_goc = pd.read_csv(TEP_YEARLY_MAU)
    ban_sao = df_goc.copy(deep=True)
    kq_1 = bo.lam_sach(df_goc)
    kq_2 = bo.lam_sach(df_goc)
    pd.testing.assert_frame_equal(df_goc, ban_sao)
    pd.testing.assert_frame_equal(kq_1, kq_2)
    assert list(kq_1.columns) == cau_hinh_mau["cot"]["ember_nam_dau_ra"]
    assert "EU" not in set(kq_1["country"])
    assert {"AUT", "DEU", "TUR", "UKR"} == set(kq_1["iso3"])
    assert pd.api.types.is_integer_dtype(kq_1["year"])
    assert pd.api.types.is_float_dtype(kq_1["generation_twh"])

    # Giu Hard coal, khong cong trung Wind/Coal/Fossil
    df_trung = pd.DataFrame(
        [
            {"Area": "United Kingdom", "ISO 3 code": " gbr ", "Year": 2024, "Area type": "Country or economy", "Electricity source": "Onshore wind", "Is aggregated source": False, "Generation (TWh)": 34.81},
            {"Area": "United Kingdom", "ISO 3 code": "gbr", "Year": 2024, "Area type": "Country or economy", "Electricity source": "Offshore wind", "Is aggregated source": False, "Generation (TWh)": 48.80},
            {"Area": "United Kingdom", "ISO 3 code": "GBR", "Year": 2024, "Area type": "Country or economy", "Electricity source": "Wind", "Is aggregated source": True, "Generation (TWh)": 83.61},
            {"Area": "United Kingdom", "ISO 3 code": "GBR", "Year": 2024, "Area type": "Country or economy", "Electricity source": "Lignite", "Is aggregated source": False, "Generation (TWh)": 0.10},
            {"Area": "United Kingdom", "ISO 3 code": "GBR", "Year": 2024, "Area type": "Country or economy", "Electricity source": "Hard coal", "Is aggregated source": True, "Generation (TWh)": 1.90},
            {"Area": "United Kingdom", "ISO 3 code": "GBR", "Year": 2024, "Area type": "Country or economy", "Electricity source": "Coal", "Is aggregated source": True, "Generation (TWh)": 2.00},
            {"Area": "United Kingdom", "ISO 3 code": "GBR", "Year": 2024, "Area type": "Country or economy", "Electricity source": "Gas", "Is aggregated source": False, "Generation (TWh)": 86.30},
            {"Area": "United Kingdom", "ISO 3 code": "GBR", "Year": 2024, "Area type": "Country or economy", "Electricity source": "Fossil", "Is aggregated source": True, "Generation (TWh)": 88.30},
            {"Area": "United Kingdom", "ISO 3 code": "GBR", "Year": 2024, "Area type": "Country or economy", "Electricity source": "Total generation", "Is aggregated source": True, "Generation (TWh)": 171.91},
        ]
    )
    theo_nguon = bo.lam_sach(df_trung).set_index("source")["generation_twh"].to_dict()
    assert theo_nguon["wind"] == pytest.approx(83.61)
    assert theo_nguon["coal"] == pytest.approx(2.00)
    assert theo_nguon["gas"] == pytest.approx(86.30)
    assert "fossil" not in theo_nguon
    assert bo.thong_ke_chi_tiet["so_cap_khong_khop"] == 0

    # Giu net_imports am, loai san luong phat am
    df_am = pd.DataFrame(
        [
            {"Area": "Austria", "ISO 3 code": "aut", "Year": 2024, "Area type": "Country or economy", "Electricity source": "Hydro", "Is aggregated source": False, "Generation (TWh)": 45.71},
            {"Area": "Austria", "ISO 3 code": "AUT", "Year": 2024, "Area type": "Country or economy", "Electricity source": "Solar", "Is aggregated source": False, "Generation (TWh)": -2.50},
            {"Area": "Austria", "ISO 3 code": "AUT", "Year": 2024, "Area type": "Country or economy", "Electricity source": "Net imports", "Is aggregated source": False, "Generation (TWh)": -6.78},
        ]
    )
    theo_am = bo.lam_sach(df_am).set_index("source")["generation_twh"].to_dict()
    assert theo_am["net_imports"] == pytest.approx(-6.78) and "solar" not in theo_am
    assert bo.thong_ke_chi_tiet["so_dong_net_imports_am_giu"] == 1
    assert bo.thong_ke_chi_tiet["so_dong_phat_am_loai"] == 1

    # Phat hien lech khi doi chieu Total generation
    df_lech = pd.DataFrame(
        [
            {"Area": "Germany", "ISO 3 code": "DEU", "Year": 2024, "Area type": "Country or economy", "Electricity source": "Solar", "Is aggregated source": False, "Generation (TWh)": 70.0},
            {"Area": "Germany", "ISO 3 code": "DEU", "Year": 2024, "Area type": "Country or economy", "Electricity source": "Total generation", "Is aggregated source": True, "Generation (TWh)": 100.0},
        ]
    )
    _ = bo.lam_sach(df_lech)
    doi_chieu = bo.bang_doi_chieu_gan_nhat
    assert len(doi_chieu) == 1 and bool(doi_chieu.iloc[0]["khop"]) is False
    assert doi_chieu.iloc[0]["chenh_lech_twh"] == pytest.approx(30.0)

    # Bat bien thong_ke() tinh tay
    df_tk = pd.DataFrame(
        [
            {"Area": "EU", "ISO 3 code": "", "Year": 2024, "Area type": "Region", "Electricity source": "Solar", "Is aggregated source": False, "Generation (TWh)": 307.3},
            {"Area": "BadISO", "ISO 3 code": "12", "Year": 2024, "Area type": "Country or economy", "Electricity source": "Solar", "Is aggregated source": False, "Generation (TWh)": 1.0},
            {"Area": "Austria", "ISO 3 code": "AUT", "Year": "abc", "Area type": "Country or economy", "Electricity source": "Solar", "Is aggregated source": False, "Generation (TWh)": 5.0},
            {"Area": "Austria", "ISO 3 code": "AUT", "Year": 2024, "Area type": "Country or economy", "Electricity source": "Solar", "Is aggregated source": False, "Generation (TWh)": "loi"},
            {"Area": "Austria", "ISO 3 code": "AUT", "Year": 2024, "Area type": "Country or economy", "Electricity source": "Solar", "Is aggregated source": False, "Generation (TWh)": 8.14},
            {"Area": "Austria", "ISO 3 code": "aut", "Year": 2024, "Area type": "Country or economy", "Electricity source": "Solar", "Is aggregated source": False, "Generation (TWh)": 8.14},
            {"Area": "Austria", "ISO 3 code": "AUT", "Year": 2024, "Area type": "Country or economy", "Electricity source": "Hydro", "Is aggregated source": False, "Generation (TWh)": 45.71},
        ]
    )
    assert len(bo.lam_sach(df_tk)) == 2
    assert bo.thong_ke() == {
        "gia_tri_thieu": 3,
        "ban_ghi_trung": 1,
        "kieu_sai": 3,
        "danh_muc_chuan_hoa": 2,
    }


def test_ember_nam_ca_bien() -> None:
    """Ca bien Ember Nam: bang rong, thieu cot, cot toan NA va rong sau loc Region."""
    bo = BoLamSachEmberNam.tu_tep_cau_hinh(TEP_CAU_HINH)
    with pytest.raises(LoiDuLieuRong):
        bo.lam_sach(pd.DataFrame())

    df_goc = pd.read_csv(TEP_YEARLY_MAU)
    with pytest.raises(LoiThieuCot, match="Generation \\(TWh\\)"):
        bo.lam_sach(df_goc.drop(columns=["Generation (TWh)"]))

    df_toan_na = df_goc.head(5).copy()
    df_toan_na["Generation (TWh)"] = pd.NA
    with pytest.raises(LoiDinhDangDuLieu, match="Generation \\(TWh\\)"):
        lam_sach_ember_nam(df_toan_na, cau_hinh=QuanLyCauHinh(TEP_CAU_HINH))

    df_region = pd.DataFrame(
        [{"Area": "EU", "ISO 3 code": "EUR", "Year": 2024, "Area type": "Region", "Electricity source": "Solar", "Is aggregated source": False, "Generation (TWh)": 100.0}]
    )
    with pytest.raises(LoiDuLieuRong):
        lam_sach_ember_nam(df_region, cau_hinh=QuanLyCauHinh(TEP_CAU_HINH))


# -------------------------------------------------------------------
# Phan 3: BoLamSachEmberThang va tich hop xuat interim
# -------------------------------------------------------------------


def test_ember_thang_luong_chinh_va_nguon_tong_hop(
    bang_ember_thang_mau: pd.DataFrame,
    cau_hinh_mau: dict,
) -> None:
    """Lam sach Ember Thang: fixture, CSV mau, doi chieu Total generation va tat loc aggregated."""
    ban_sao = bang_ember_thang_mau.copy(deep=True)
    bo = BoLamSachEmberThang(cau_hinh_mau)
    kq_1 = bo.lam_sach(bang_ember_thang_mau)
    kq_2 = lam_sach_ember_thang(bang_ember_thang_mau, cau_hinh_mau)
    pd.testing.assert_frame_equal(bang_ember_thang_mau, ban_sao)
    pd.testing.assert_frame_equal(kq_1, kq_2)
    assert list(kq_1.columns) == cau_hinh_mau["cot"]["ember_thang_dau_ra"]
    assert len(kq_1) == 3 and "NAN" not in set(kq_1["iso3"])

    bel = kq_1[kq_1["iso3"] == "BEL"].iloc[0]
    assert bel["source"] == "wind" and bel["season"] == "Summer" and bel["generation_twh"] == pytest.approx(0.5)
    deu = kq_1[kq_1["iso3"] == "DEU"].iloc[0]
    assert deu["source"] == "coal" and deu["season"] == "Winter" and deu["generation_twh"] == pytest.approx(12.5)
    aut = kq_1[kq_1["iso3"] == "AUT"].iloc[0]
    assert aut["source"] == "net_imports" and aut["season"] == "Spring" and aut["generation_twh"] == pytest.approx(-1.25)

    doi_chieu = bo.bang_doi_chieu_gan_nhat
    assert len(doi_chieu) == 1 and bool(doi_chieu.iloc[0]["khop"]) is True
    assert bo.kiem_tra_nhat_quan(bang_ember_thang_mau, kq_1, nguong_lech_twh=0.0)["khop"].all()

    ma_bam_truoc = hashlib.sha256(TEP_MONTHLY_MAU.read_bytes()).hexdigest()
    kq_csv = lam_sach_ember_thang(pd.read_csv(TEP_MONTHLY_MAU), cau_hinh_mau)
    assert ma_bam_truoc == hashlib.sha256(TEP_MONTHLY_MAU.read_bytes()).hexdigest()
    assert not kq_csv.empty and list(kq_csv.columns) == cau_hinh_mau["cot"]["ember_thang_dau_ra"]

    cfg_tat = copy.deepcopy(cau_hinh_mau)
    cfg_tat["doc_du_lieu"]["ember_chi_lay_nguon_thanh_phan"] = False
    df_cha_con = pd.DataFrame(
        [
            {"Area": "Germany", "ISO 3 code": "DEU", "Date": "2024-01-01", "Area type": "Country or economy", "Electricity source": "Onshore wind", "Is aggregated source": False, "Generation (TWh)": 15.0},
            {"Area": "Germany", "ISO 3 code": "DEU", "Date": "2024-01-01", "Area type": "Country or economy", "Electricity source": "Offshore wind", "Is aggregated source": False, "Generation (TWh)": 3.0},
            {"Area": "Germany", "ISO 3 code": "DEU", "Date": "2024-01-01", "Area type": "Country or economy", "Electricity source": "Wind", "Is aggregated source": True, "Generation (TWh)": 18.0},
            {"Area": "Vietnam", "ISO 3 code": "VNM", "Date": "2024-01-01", "Area type": "Country or economy", "Electricity source": "Wind", "Is aggregated source": True, "Generation (TWh)": 2.5},
        ]
    )
    kq_tat = BoLamSachEmberThang(cfg_tat).lam_sach(df_cha_con)
    assert kq_tat[kq_tat["iso3"] == "DEU"]["generation_twh"].iloc[0] == pytest.approx(18.0)
    assert kq_tat[kq_tat["iso3"] == "VNM"]["generation_twh"].iloc[0] == pytest.approx(2.5)


def test_lam_sach_ember_thang_bat_bien_thong_ke_tinh_tay(cau_hinh_mau: dict) -> None:
    """Kiem thu bat bien: doi chieu 4 khoa thong_ke() voi dap so tinh tay."""
    df_mau = pd.DataFrame(
        [
            {"Area": "Belgium", "ISO 3 code": "BEL", "Date": "2022-06-01", "Area type": "Country or economy", "Electricity source": "Onshore wind", "Is aggregated source": False, "Generation (TWh)": 1.0},
            {"Area": "Belgium", "ISO 3 code": "BEL", "Date": "2022-06-01", "Area type": "Country or economy", "Electricity source": "Onshore wind", "Is aggregated source": False, "Generation (TWh)": 1.0},
            {"Area": "Belgium", "ISO 3 code": "BEL", "Date": "2022-06-01", "Area type": "Country or economy", "Electricity source": "solar", "Is aggregated source": False, "Generation (TWh)": 2.0},
            {"Area": "France", "ISO 3 code": "123", "Date": "2022-06-01", "Area type": "Country or economy", "Electricity source": "Solar", "Is aggregated source": False, "Generation (TWh)": 3.0},
            {"Area": "France", "ISO 3 code": "FRA", "Date": "sai-ngay", "Area type": "Country or economy", "Electricity source": "Solar", "Is aggregated source": False, "Generation (TWh)": 3.0},
            {"Area": "France", "ISO 3 code": "FRA", "Date": "2022-06-01", "Area type": "Country or economy", "Electricity source": "Solar", "Is aggregated source": False, "Generation (TWh)": "abc"},
            {"Area": "Germany", "ISO 3 code": None, "Date": "2022-06-01", "Area type": "Country or economy", "Electricity source": "Hydro", "Is aggregated source": False, "Generation (TWh)": 4.0},
            {"Area": "Austria", "ISO 3 code": "AUT", "Date": "2022-06-01", "Area type": "Country or economy", "Electricity source": "Solar", "Is aggregated source": False, "Generation (TWh)": -0.5},
            {"Area": "Europe", "ISO 3 code": "EUR", "Date": "2022-06-01", "Area type": "Region", "Electricity source": "Solar", "Is aggregated source": False, "Generation (TWh)": 99.0},
        ]
    )
    bo = BoLamSachEmberThang(cau_hinh_mau)
    assert len(bo.lam_sach(df_mau)) == 2
    assert bo.thong_ke() == {
        "gia_tri_thieu": 4,
        "ban_ghi_trung": 1,
        "kieu_sai": 3,
        "danh_muc_chuan_hoa": 2,
    }


def test_ember_thang_ca_bien(
    bang_ember_thang_mau: pd.DataFrame,
    cau_hinh_mau: dict,
) -> None:
    """Ca bien Ember Thang: rong, thieu Date, Date/Generation toan NA, rong sau loc Region."""
    with pytest.raises(LoiDuLieuRong):
        lam_sach_ember_thang(pd.DataFrame(), cau_hinh_mau)

    with pytest.raises(LoiThieuCot, match="Date"):
        lam_sach_ember_thang(bang_ember_thang_mau.drop(columns=["Date"]), cau_hinh_mau)

    df_date_na = bang_ember_thang_mau.copy()
    df_date_na["Date"] = pd.NA
    with pytest.raises(LoiDinhDangDuLieu, match="Date"):
        lam_sach_ember_thang(df_date_na, cau_hinh_mau)

    df_gen_na = bang_ember_thang_mau.copy()
    df_gen_na["Generation (TWh)"] = pd.NA
    with pytest.raises(LoiDinhDangDuLieu, match="Generation"):
        lam_sach_ember_thang(df_gen_na, cau_hinh_mau)

    df_region = pd.DataFrame(
        [{"Area": "World", "ISO 3 code": "WLD", "Date": "2020-01-01", "Area type": "Region", "Electricity source": "Solar", "Is aggregated source": False, "Generation (TWh)": 10.0}]
    )
    with pytest.raises(LoiDuLieuRong):
        lam_sach_ember_thang(df_region, cau_hinh_mau)


def test_chay_lam_sach_ember_thang_luu_tep_interim(
    tmp_path: Path,
    cau_hinh_mau: dict,
) -> None:
    """Kiem tra chay_lam_sach_ember_thang doc tu raw va xuat CSV ra interim."""
    thu_muc_raw = tmp_path / "raw"
    thu_muc_interim = tmp_path / "interim"
    thu_muc_raw.mkdir(parents=True, exist_ok=True)
    (thu_muc_raw / "ember_monthly_test.csv").write_bytes(TEP_MONTHLY_MAU.read_bytes())

    cau_hinh_tam = copy.deepcopy(cau_hinh_mau)
    cau_hinh_tam["duong_dan"]["raw"] = str(thu_muc_raw)
    cau_hinh_tam["duong_dan"]["interim"] = str(thu_muc_interim)
    cau_hinh_tam["tep_du_lieu"]["san_luong_dien_theo_thang"] = "ember_monthly_test.csv"

    tep_yaml = tmp_path / "cau_hinh_test.yaml"
    tep_yaml.write_text(
        yaml.safe_dump(cau_hinh_tam, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    tep_ket_qua = chay_lam_sach_ember_thang(tep_yaml)
    assert tep_ket_qua == thu_muc_interim / cau_hinh_mau["tep_du_lieu"]["ember_thang_sach"]
    assert tep_ket_qua.is_file()
    df_doc_lai = pd.read_csv(tep_ket_qua)
    assert not df_doc_lai.empty
    assert list(df_doc_lai.columns) == cau_hinh_mau["cot"]["ember_thang_dau_ra"]


# -------------------------------------------------------------------
# Phan 4: BoLamSachWorldBank
# -------------------------------------------------------------------


def test_world_bank_luong_chinh_va_phan_tang_theo_nam(cau_hinh_mau: dict) -> None:
    """Lam sach WB: tep mau, phan tang quartile rieng tung nam, trung bien va < 4 quoc gia."""
    bo = BoLamSachWorldBank.tu_tep_cau_hinh(TEP_CAU_HINH)
    df_goc = pd.read_csv(TEP_WB_MAU)
    ban_sao = df_goc.copy(deep=True)
    kq_1 = bo.lam_sach(df_goc)
    kq_2 = bo.lam_sach(df_goc)
    pd.testing.assert_frame_equal(df_goc, ban_sao)
    pd.testing.assert_frame_equal(kq_1, kq_2)
    assert list(kq_1.columns) == cau_hinh_mau["cot"]["world_bank_dau_ra"]
    assert len(kq_1) == 4
    assert pd.api.types.is_integer_dtype(kq_1["year"])
    assert pd.api.types.is_float_dtype(kq_1["gdp_per_capita_ppp_2021"])
    assert dict(zip(kq_1["iso3"], kq_1["gdp_tier"])) == {
        "VNM": "Q1_thap",
        "TUR": "Q2_trung_binh_thap",
        "DEU": "Q3_trung_binh_cao",
        "AUT": "Q4_cao",
    }

    # Cung muc GDP 20000 nhung thuoc Q4 nam 2020 va Q1 nam 2024
    df_nam = pd.DataFrame(
        [
            {"countryiso3code": "AAA", "country_name": "Nuoc A", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": 2020, "value": 5000.0},
            {"countryiso3code": "BBB", "country_name": "Nuoc B", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": 2020, "value": 10000.0},
            {"countryiso3code": "CCC", "country_name": "Nuoc C", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": 2020, "value": 15000.0},
            {"countryiso3code": "VNM", "country_name": "Viet Nam", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": 2020, "value": 20000.0},
            {"countryiso3code": "VNM", "country_name": "Viet Nam", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": 2024, "value": 20000.0},
            {"countryiso3code": "AAA", "country_name": "Nuoc A", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": 2024, "value": 30000.0},
            {"countryiso3code": "BBB", "country_name": "Nuoc B", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": 2024, "value": 40000.0},
            {"countryiso3code": "CCC", "country_name": "Nuoc C", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": 2024, "value": 50000.0},
        ]
    )
    kq_nam = bo.lam_sach(df_nam)
    assert kq_nam[(kq_nam["iso3"] == "VNM") & (kq_nam["year"] == 2020)]["gdp_tier"].iloc[0] == "Q4_cao"
    assert kq_nam[(kq_nam["iso3"] == "VNM") & (kq_nam["year"] == 2024)]["gdp_tier"].iloc[0] == "Q1_thap"

    # Trung bien GDP va nam co it hon 4 quoc gia
    df_bien = pd.DataFrame(
        [
            {"countryiso3code": "AAA", "country_name": "Nuoc A", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": 2021, "value": 10000.0},
            {"countryiso3code": "BBB", "country_name": "Nuoc B", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": 2021, "value": 10000.0},
            {"countryiso3code": "CCC", "country_name": "Nuoc C", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": 2021, "value": 10000.0},
            {"countryiso3code": "DDD", "country_name": "Nuoc D", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": 2021, "value": 10000.0},
            {"countryiso3code": "AAA", "country_name": "Nuoc A", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": 2022, "value": 8000.0},
            {"countryiso3code": "BBB", "country_name": "Nuoc B", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": 2022, "value": 45000.0},
        ]
    )
    kq_bien = bo.lam_sach(df_bien)
    assert len(kq_bien) == 6 and kq_bien["gdp_tier"].isna().sum() == 0
    assert set(kq_bien["gdp_tier"]).issubset(set(bo.nhan_nhom_gdp))


def test_lam_sach_world_bank_xu_ly_khuyet_tat_va_thong_ke_tinh_tay() -> None:
    """Kiem thu bat bien: so sanh thong_ke() voi so lieu tinh tay tung khuyet tat."""
    df_tho = pd.DataFrame(
        [
            {"countryiso3code": " vnm ", "country_name": " Viet Nam ", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": "2024", "value": "15000.5"},
            {"countryiso3code": "TUR", "country_name": "Turkiye", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": "2024", "value": "39000.0"},
            {"countryiso3code": "DEU", "country_name": "Germany", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": "2024", "value": "63000.0"},
            {"countryiso3code": "AUT", "country_name": "Austria", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": "2024", "value": "65000.0"},
            {"countryiso3code": "VNM", "country_name": "Viet Nam", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": "2024", "value": "15000.5"},
            {"countryiso3code": "   ", "country_name": "High income", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": "2024", "value": "55000.0"},
            {"countryiso3code": "1A", "country_name": "Arab World", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": "2024", "value": "18000.0"},
            {"countryiso3code": "FRA", "country_name": "France", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": "2024", "value": None},
            {"countryiso3code": "ITA", "country_name": "Italy", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": "2024", "value": "khong_phai_so"},
            {"countryiso3code": "ESP", "country_name": "Spain", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": "2024", "value": "-120.0"},
            {"countryiso3code": "POL", "country_name": "Poland", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": "2024", "value": "0"},
            {"countryiso3code": "JPN", "country_name": "Japan", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": "1999", "value": "41000.0"},
            {"countryiso3code": "USA", "country_name": "United States", "indicator_id": "SP.POP.TOTL", "date": "2024", "value": "335000000"},
        ]
    )
    bo = BoLamSachWorldBank.tu_tep_cau_hinh(TEP_CAU_HINH)
    df_sach = bo.lam_sach(df_tho)
    assert len(df_sach) == 4
    assert bo.thong_ke() == {
        "gia_tri_thieu": 4,
        "ban_ghi_trung": 1,
        "kieu_sai": 2,
        "danh_muc_chuan_hoa": 1,
    }
    chi_tiet = bo.thong_ke_chi_tiet
    assert chi_tiet["so_dong_vao"] == 13 and chi_tiet["so_dong_ra"] == 4
    assert chi_tiet["so_dong_gdp_am_hoac_khong"] == 2
    assert chi_tiet["so_dong_ngoai_khoang_nam"] == 1
    assert chi_tiet["so_dong_sai_chi_so_loai"] == 1


def test_world_bank_ca_bien() -> None:
    """Ca bien World Bank: rong, thieu value, value/date toan thieu/sai va het dong sau loc."""
    cfg = QuanLyCauHinh(TEP_CAU_HINH)
    df_rong = pd.DataFrame(
        columns=["countryiso3code", "country_name", "indicator_id", "date", "value"]
    )
    with pytest.raises(LoiDuLieuRong):
        lam_sach_world_bank(df_rong, cau_hinh=cfg)

    df_goc = pd.read_csv(TEP_WB_MAU)
    with pytest.raises(LoiThieuCot, match="value"):
        lam_sach_world_bank(df_goc.drop(columns=["value"]), cau_hinh=cfg)

    df_na_val = df_goc.copy()
    df_na_val["value"] = pd.NA
    with pytest.raises(LoiDinhDangDuLieu, match="value"):
        lam_sach_world_bank(df_na_val, cau_hinh=cfg)

    df_sai_date = df_goc.copy()
    df_sai_date["date"] = "khong_phai_nam"
    with pytest.raises(LoiDinhDangDuLieu, match="date"):
        lam_sach_world_bank(df_sai_date, cau_hinh=cfg)

    df_ngoai_nam = pd.DataFrame(
        [{"countryiso3code": "VNM", "country_name": "Viet Nam", "indicator_id": "NY.GDP.PCAP.PP.KD", "date": 1995, "value": 4500.0}]
    )
    with pytest.raises(LoiDuLieuRong):
        lam_sach_world_bank(df_ngoai_nam, cau_hinh=cfg)