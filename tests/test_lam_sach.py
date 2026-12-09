"""Bo kiem thu tong hop cho cac module lam sach du lieu Ember Nam, Ember Thang va World Bank."""

from __future__ import annotations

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

from co_cau_dien_gdp.cau_hinh import QuanLyCauHinh  # noqa: E402
from co_cau_dien_gdp.lam_sach_ember_nam import (  # noqa: E402
    BoLamSachEmberNam,
    lam_sach_ember_nam,
)
from co_cau_dien_gdp.lam_sach_ember_thang import (  # noqa: E402
    BoLamSachEmberThang,
    chay_lam_sach_ember_thang,
    chuan_hoa_cot_va_kieu,
    chuan_hoa_nguon_va_gop,
    kiem_tra_bat_thuong_san_luong,
    kiem_tra_cot_ember_thang,
    lam_sach_ember_thang,
    loc_quoc_gia_va_nguon_thanh_phan,
    trich_xuat_thoi_gian_va_mua,
)
from co_cau_dien_gdp.lam_sach_world_bank import (  # noqa: E402
    BoLamSachWorldBank,
    lam_sach_world_bank,
)
from co_cau_dien_gdp.lop_co_so import (  # noqa: E402
    LoiDinhDangDuLieu,
    LoiDuLieuRong,
    LoiThieuCot,
)

TEP_CAU_HINH = THU_MUC_GOC / "cau_hinh.yaml"
TEP_YEARLY_MAU = Path(__file__).resolve().parent / "du_lieu_mau" / "ember_yearly_mau.csv"
THU_MUC_MAU = Path(__file__).resolve().parent / "du_lieu_mau"
TEP_MONTHLY_MAU = THU_MUC_MAU / "ember_monthly_mau.csv"
TEP_WB_MAU = Path(__file__).resolve().parent / "du_lieu_mau" / "wb_gdp_bo_dem_mau.csv"


def _tao_bang_ember_mau(cac_dong: list[dict[str, object]]) -> pd.DataFrame:
    """Tao nhanh DataFrame dung du 7 cot goc Ember Yearly cho kiem thu."""
    return pd.DataFrame(cac_dong)


def test_lam_sach_ember_nam_du_lieu_mau_hop_le() -> None:
    """Lam sach thanh cong tep mau Ember Yearly, giu dung 5 cot va khong sua df goc."""
    df_goc = pd.read_csv(TEP_YEARLY_MAU)
    ban_sao = df_goc.copy(deep=True)
    bo_lam_sach = BoLamSachEmberNam.tu_tep_cau_hinh(TEP_CAU_HINH)

    df_sach_1 = bo_lam_sach.lam_sach(df_goc)
    df_sach_2 = bo_lam_sach.lam_sach(df_goc)

    pd.testing.assert_frame_equal(df_goc, ban_sao)
    pd.testing.assert_frame_equal(df_sach_1, df_sach_2)
    assert list(df_sach_1.columns) == [
        "country",
        "iso3",
        "year",
        "source",
        "generation_twh",
    ]
    assert "EU" not in set(df_sach_1["country"])
    assert {"AUT", "DEU", "TUR", "UKR"} == set(df_sach_1["iso3"])
    assert pd.api.types.is_integer_dtype(df_sach_1["year"])
    assert pd.api.types.is_float_dtype(df_sach_1["generation_twh"])


def test_lam_sach_ember_nam_giu_hard_coal_va_khong_cong_trung() -> None:
    """Giu duoc Hard coal (Is aggregated=True) va khong cong trung Wind/Coal/Fossil."""
    df_tho = _tao_bang_ember_mau(
        [
            {
                "Area": "United Kingdom",
                "ISO 3 code": " gbr ",
                "Year": 2024,
                "Area type": "Country or economy",
                "Electricity source": "Onshore wind",
                "Is aggregated source": False,
                "Generation (TWh)": 34.81,
            },
            {
                "Area": "United Kingdom",
                "ISO 3 code": "gbr",
                "Year": 2024,
                "Area type": "Country or economy",
                "Electricity source": "Offshore wind",
                "Is aggregated source": False,
                "Generation (TWh)": 48.80,
            },
            {
                "Area": "United Kingdom",
                "ISO 3 code": "GBR",
                "Year": 2024,
                "Area type": "Country or economy",
                "Electricity source": "Wind",
                "Is aggregated source": True,
                "Generation (TWh)": 83.61,
            },
            {
                "Area": "United Kingdom",
                "ISO 3 code": "GBR",
                "Year": 2024,
                "Area type": "Country or economy",
                "Electricity source": "Lignite",
                "Is aggregated source": False,
                "Generation (TWh)": 0.10,
            },
            {
                "Area": "United Kingdom",
                "ISO 3 code": "GBR",
                "Year": 2024,
                "Area type": "Country or economy",
                "Electricity source": "Hard coal",
                "Is aggregated source": True,
                "Generation (TWh)": 1.90,
            },
            {
                "Area": "United Kingdom",
                "ISO 3 code": "GBR",
                "Year": 2024,
                "Area type": "Country or economy",
                "Electricity source": "Coal",
                "Is aggregated source": True,
                "Generation (TWh)": 2.00,
            },
            {
                "Area": "United Kingdom",
                "ISO 3 code": "GBR",
                "Year": 2024,
                "Area type": "Country or economy",
                "Electricity source": "Gas",
                "Is aggregated source": False,
                "Generation (TWh)": 86.30,
            },
            {
                "Area": "United Kingdom",
                "ISO 3 code": "GBR",
                "Year": 2024,
                "Area type": "Country or economy",
                "Electricity source": "Fossil",
                "Is aggregated source": True,
                "Generation (TWh)": 88.30,
            },
            {
                "Area": "United Kingdom",
                "ISO 3 code": "GBR",
                "Year": 2024,
                "Area type": "Country or economy",
                "Electricity source": "Total generation",
                "Is aggregated source": True,
                "Generation (TWh)": 171.91,
            },
        ]
    )

    bo_lam_sach = BoLamSachEmberNam(QuanLyCauHinh(TEP_CAU_HINH))
    df_sach = bo_lam_sach.lam_sach(df_tho)
    theo_nguon = df_sach.set_index("source")["generation_twh"].to_dict()

    assert theo_nguon["wind"] == pytest.approx(83.61)
    assert theo_nguon["coal"] == pytest.approx(2.00)
    assert theo_nguon["gas"] == pytest.approx(86.30)
    assert "fossil" not in theo_nguon
    assert bo_lam_sach.thong_ke_chi_tiet["so_cap_khong_khop"] == 0


def test_lam_sach_ember_nam_giu_net_imports_am_va_loai_phat_am() -> None:
    """Giu net_imports am (xuat khau rong) nhung loai san luong am o nguon phat."""
    df_tho = _tao_bang_ember_mau(
        [
            {
                "Area": "Austria",
                "ISO 3 code": "aut",
                "Year": 2024,
                "Area type": "Country or economy",
                "Electricity source": "Hydro",
                "Is aggregated source": False,
                "Generation (TWh)": 45.71,
            },
            {
                "Area": "Austria",
                "ISO 3 code": "AUT",
                "Year": 2024,
                "Area type": "Country or economy",
                "Electricity source": "Solar",
                "Is aggregated source": False,
                "Generation (TWh)": -2.50,
            },
            {
                "Area": "Austria",
                "ISO 3 code": "AUT",
                "Year": 2024,
                "Area type": "Country or economy",
                "Electricity source": "Net imports",
                "Is aggregated source": False,
                "Generation (TWh)": -6.78,
            },
        ]
    )

    bo_lam_sach = BoLamSachEmberNam.tu_tep_cau_hinh(TEP_CAU_HINH)
    df_sach = bo_lam_sach.lam_sach(df_tho)
    theo_nguon = df_sach.set_index("source")["generation_twh"].to_dict()

    assert theo_nguon["hydro"] == pytest.approx(45.71)
    assert theo_nguon["net_imports"] == pytest.approx(-6.78)
    assert "solar" not in theo_nguon
    assert bo_lam_sach.thong_ke_chi_tiet["so_dong_net_imports_am_giu"] == 1
    assert bo_lam_sach.thong_ke_chi_tiet["so_dong_phat_am_loai"] == 1


def test_lam_sach_ember_nam_bat_bien_thong_ke_tinh_tay() -> None:
    """Kiem thu bat bien: so sanh thong_ke() voi dap so tinh tay tren tap nho."""
    # Tap mau gom:
    # - 1 dong khu vuc EU (bi loai khi loc quoc gia, khong tinh vao thieu bat buoc)
    # - 1 dong thieu gia tri (ISO3='12' khong hop le) -> gia_tri_thieu = 1
    # - 2 dong sai kieu (1 Year='abc', 1 Generation='loi') -> kieu_sai = 2,
    #   va 2 dong nay sau khi coerce tro thanh NaN nen cung bi dem vao gia_tri_thieu -> +2
    #   => tong gia_tri_thieu = 3, kieu_sai = 2
    # - 1 dong trung lap chinh xac (AUT, 2024, Solar) -> ban_ghi_trung = 1
    # - 2 dong hop le duoc doi ten chuan hoa ('Solar'->'solar', 'Hydro'->'hydro')
    #   => danh_muc_chuan_hoa = 2
    df_tho = _tao_bang_ember_mau(
        [
            {
                "Area": "EU",
                "ISO 3 code": "",
                "Year": 2024,
                "Area type": "Region",
                "Electricity source": "Solar",
                "Is aggregated source": False,
                "Generation (TWh)": 307.3,
            },
            {
                "Area": "BadISO",
                "ISO 3 code": "12",
                "Year": 2024,
                "Area type": "Country or economy",
                "Electricity source": "Solar",
                "Is aggregated source": False,
                "Generation (TWh)": 1.0,
            },
            {
                "Area": "Austria",
                "ISO 3 code": "AUT",
                "Year": "abc",
                "Area type": "Country or economy",
                "Electricity source": "Solar",
                "Is aggregated source": False,
                "Generation (TWh)": 5.0,
            },
            {
                "Area": "Austria",
                "ISO 3 code": "AUT",
                "Year": 2024,
                "Area type": "Country or economy",
                "Electricity source": "Solar",
                "Is aggregated source": False,
                "Generation (TWh)": "loi",
            },
            {
                "Area": "Austria",
                "ISO 3 code": "AUT",
                "Year": 2024,
                "Area type": "Country or economy",
                "Electricity source": "Solar",
                "Is aggregated source": False,
                "Generation (TWh)": 8.14,
            },
            {
                "Area": "Austria",
                "ISO 3 code": "aut",
                "Year": 2024,
                "Area type": "Country or economy",
                "Electricity source": "Solar",
                "Is aggregated source": False,
                "Generation (TWh)": 8.14,
            },
            {
                "Area": "Austria",
                "ISO 3 code": "AUT",
                "Year": 2024,
                "Area type": "Country or economy",
                "Electricity source": "Hydro",
                "Is aggregated source": False,
                "Generation (TWh)": 45.71,
            },
        ]
    )

    bo_lam_sach = BoLamSachEmberNam.tu_tep_cau_hinh(TEP_CAU_HINH)
    df_sach = bo_lam_sach.lam_sach(df_tho)
    tk = bo_lam_sach.thong_ke()

    assert len(df_sach) == 2
    assert tk == {
        "gia_tri_thieu": 3,
        "ban_ghi_trung": 1,
        "kieu_sai": 2,
        "danh_muc_chuan_hoa": 2,
    }


def test_lam_sach_ember_nam_doi_chieu_phat_hien_lech() -> None:
    """Phat hien cap (iso3, year) co tong thanh phan lech voi Total generation."""
    df_tho = _tao_bang_ember_mau(
        [
            {
                "Area": "Germany",
                "ISO 3 code": "DEU",
                "Year": 2024,
                "Area type": "Country or economy",
                "Electricity source": "Solar",
                "Is aggregated source": False,
                "Generation (TWh)": 70.0,
            },
            {
                "Area": "Germany",
                "ISO 3 code": "DEU",
                "Year": 2024,
                "Area type": "Country or economy",
                "Electricity source": "Total generation",
                "Is aggregated source": True,
                "Generation (TWh)": 100.0,
            },
        ]
    )
    bo_lam_sach = BoLamSachEmberNam.tu_tep_cau_hinh(TEP_CAU_HINH)
    _ = bo_lam_sach.lam_sach(df_tho)
    doi_chieu = bo_lam_sach.bang_doi_chieu_gan_nhat

    assert len(doi_chieu) == 1
    assert bool(doi_chieu.iloc[0]["khop"]) is False
    assert doi_chieu.iloc[0]["chenh_lech_twh"] == pytest.approx(30.0)


def test_lam_sach_ember_nam_ca_bien_bang_rong() -> None:
    """Phat LoiDuLieuRong khi truyen vao DataFrame rong."""
    bo_lam_sach = BoLamSachEmberNam.tu_tep_cau_hinh(TEP_CAU_HINH)

    with pytest.raises(LoiDuLieuRong):
        bo_lam_sach.lam_sach(pd.DataFrame())


def test_lam_sach_ember_nam_ca_bien_thieu_cot_bat_buoc() -> None:
    """Phat LoiThieuCot khi DataFrame thieu cot bat buoc 'Generation (TWh)'."""
    df_thieu = pd.read_csv(TEP_YEARLY_MAU).drop(columns=["Generation (TWh)"])
    bo_lam_sach = BoLamSachEmberNam.tu_tep_cau_hinh(TEP_CAU_HINH)

    with pytest.raises(LoiThieuCot, match="Generation \\(TWh\\)"):
        bo_lam_sach.lam_sach(df_thieu)


def test_lam_sach_ember_nam_ca_bien_cot_toan_gia_tri_thieu() -> None:
    """Phat LoiDinhDangDuLieu khi cot Generation (TWh) toan gia tri thieu."""
    df_toan_thieu = pd.read_csv(TEP_YEARLY_MAU).head(5).copy()
    df_toan_thieu["Generation (TWh)"] = pd.NA

    with pytest.raises(LoiDinhDangDuLieu, match="Generation \\(TWh\\)"):
        lam_sach_ember_nam(df_toan_thieu, cau_hinh=QuanLyCauHinh(TEP_CAU_HINH))


def test_lam_sach_ember_nam_luu_du_lieu_va_phuong_thuc_dac_biet(tmp_path: Path) -> None:
    """Kiem tra luu_du_lieu ra CSV va cac phuong thuc __repr__, __eq__."""
    df_tho = pd.read_csv(TEP_YEARLY_MAU)
    bo_1 = BoLamSachEmberNam.tu_tep_cau_hinh(TEP_CAU_HINH)
    bo_2 = BoLamSachEmberNam(QuanLyCauHinh(TEP_CAU_HINH))

    assert bo_1 == bo_2
    assert "BoLamSachEmberNam" in repr(bo_1)

    df_sach = bo_1.lam_sach(df_tho)
    tep_dich = tmp_path / "ember_yearly_clean.csv"
    duong_dan = bo_1.luu_du_lieu(df_sach, duong_dan_ra=tep_dich)

    assert duong_dan.is_file()
    df_doc_lai = pd.read_csv(duong_dan)
    assert len(df_doc_lai) == len(df_sach)
    assert list(df_doc_lai.columns) == [
        "country",
        "iso3",
        "year",
        "source",
        "generation_twh",
    ]


# -------------------------------------------------------------------


@pytest.fixture
def cau_hinh_mau() -> dict:
    """Doc cau hinh chuan tu cau_hinh.yaml."""
    return QuanLyCauHinh(THU_MUC_GOC / "cau_hinh.yaml").du_lieu


@pytest.fixture
def bang_ember_thang_mau() -> pd.DataFrame:
    """Tao DataFrame Ember Monthly tong hop da dang tinh huong kiem thu."""
    return pd.DataFrame(
        [
            {
                "Area": "Belgium",
                "ISO 3 code": "bel",
                "Date": "2020-07-01",
                "Area type": "Country or economy",
                "Electricity source": "Onshore wind",
                "Is aggregated source": False,
                "Generation (TWh)": 0.30,
            },
            {
                "Area": "Belgium",
                "ISO 3 code": "BEL",
                "Date": "2020-07-01",
                "Area type": "Country or economy",
                "Electricity source": "Offshore wind",
                "Is aggregated source": False,
                "Generation (TWh)": 0.20,
            },
            {
                "Area": "Belgium",
                "ISO 3 code": "BEL",
                "Date": "2020-07-01",
                "Area type": "Country or economy",
                "Electricity source": "Offshore wind",
                "Is aggregated source": False,
                "Generation (TWh)": 0.20,
            },
            {
                "Area": "Germany",
                "ISO 3 code": "DEU",
                "Date": "2021-01-01",
                "Area type": "Country or economy",
                "Electricity source": "Hard coal",
                "Is aggregated source": True,
                "Generation (TWh)": 12.5,
            },
            {
                "Area": "Germany",
                "ISO 3 code": "DEU",
                "Date": "2021-01-01",
                "Area type": "Country or economy",
                "Electricity source": "Total generation",
                "Is aggregated source": True,
                "Generation (TWh)": 50.0,
            },
            {
                "Area": "Europe",
                "ISO 3 code": "EUR",
                "Date": "2021-01-01",
                "Area type": "Region",
                "Electricity source": "Solar",
                "Is aggregated source": False,
                "Generation (TWh)": 100.0,
            },
            {
                "Area": "Austria",
                "ISO 3 code": "AUT",
                "Date": "2022-04-01",
                "Area type": "Country or economy",
                "Electricity source": "Net imports",
                "Is aggregated source": False,
                "Generation (TWh)": -1.25,
            },
            {
                "Area": "Austria",
                "ISO 3 code": "AUT",
                "Date": "2022-04-01",
                "Area type": "Country or economy",
                "Electricity source": "Solar",
                "Is aggregated source": False,
                "Generation (TWh)": -0.4,
            },
            {
                "Area": "Vietnam",
                "ISO 3 code": "VNM",
                "Date": "2008-10-01",
                "Area type": "Country or economy",
                "Electricity source": "Hydro",
                "Is aggregated source": False,
                "Generation (TWh)": 2.1,
            },
            {
                "Area": "UnknownLand",
                "ISO 3 code": None,
                "Date": "2022-05-01",
                "Area type": "Country or economy",
                "Electricity source": "Solar",
                "Is aggregated source": False,
                "Generation (TWh)": 5.0,
            },
        ]
    )


def test_lam_sach_ember_thang_tong_hop_day_du(
    bang_ember_thang_mau: pd.DataFrame,
    cau_hinh_mau: dict,
) -> None:
    """Kiem tra toan bo pipeline lam sach tren nhieu tinh huong bien."""
    ban_sao_goc = bang_ember_thang_mau.copy(deep=True)
    ket_qua, thong_ke = lam_sach_ember_thang(bang_ember_thang_mau, cau_hinh_mau)

    pd.testing.assert_frame_equal(bang_ember_thang_mau, ban_sao_goc)

    assert list(ket_qua.columns) == cau_hinh_mau["cot"]["ember_thang_dau_ra"]
    assert len(ket_qua) == 3
    assert "NAN" not in set(ket_qua["iso3"])

    dong_bel = ket_qua[ket_qua["iso3"] == "BEL"].iloc[0]
    assert dong_bel["source"] == "wind"
    assert dong_bel["season"] == "Summer"
    assert dong_bel["year"] == 2020
    assert dong_bel["month"] == 7
    assert dong_bel["generation_twh"] == pytest.approx(0.5)

    dong_deu = ket_qua[ket_qua["iso3"] == "DEU"].iloc[0]
    assert dong_deu["source"] == "coal"
    assert dong_deu["season"] == "Winter"
    assert dong_deu["generation_twh"] == pytest.approx(12.5)

    dong_aut = ket_qua[ket_qua["iso3"] == "AUT"].iloc[0]
    assert dong_aut["source"] == "net_imports"
    assert dong_aut["season"] == "Spring"
    assert dong_aut["generation_twh"] == pytest.approx(-1.25)

    assert thong_ke["so_trung_khoa"] == 1
    assert thong_ke["so_am_bat_thuong_da_loai"] == 1
    assert thong_ke["so_am_net_imports_giu_lai"] == 1


def test_lam_sach_tren_tep_mau_csv(cau_hinh_mau: dict) -> None:
    """Chay lam sach tren tep ember_monthly_mau.csv va dam bao khong sua tep goc."""
    ma_bam_truoc = hashlib.sha256(TEP_MONTHLY_MAU.read_bytes()).hexdigest()
    df_tho = pd.read_csv(TEP_MONTHLY_MAU)

    ket_qua, _ = lam_sach_ember_thang(df_tho, cau_hinh_mau)
    ma_bam_sau = hashlib.sha256(TEP_MONTHLY_MAU.read_bytes()).hexdigest()

    assert ma_bam_truoc == ma_bam_sau
    assert not ket_qua.empty
    assert list(ket_qua.columns) == cau_hinh_mau["cot"]["ember_thang_dau_ra"]


def test_cac_buoc_thanh_phan_rieng_le(cau_hinh_mau: dict) -> None:
    """Kiem tra tung ham buoc nho: loc, chuan hoa cot, gop nguon, mua, bat thuong."""
    df_buoc_0 = pd.DataFrame(
        [
            {
                "Area": "  France  ",
                "ISO 3 code": "fra",
                "Date": "2023-12-01",
                "Area type": "Country or economy",
                "Electricity source": "Onshore wind",
                "Is aggregated source": False,
                "Generation (TWh)": "3.25",
            },
            {
                "Area": "France",
                "ISO 3 code": "FRA",
                "Date": "2023-12-01",
                "Area type": "Country or economy",
                "Electricity source": "Onshore wind",
                "Is aggregated source": False,
                "Generation (TWh)": "3.25",
            },
            {
                "Area": "MissingIso",
                "ISO 3 code": float("nan"),
                "Date": "2023-12-01",
                "Area type": "Country or economy",
                "Electricity source": "Solar",
                "Is aggregated source": False,
                "Generation (TWh)": "1.0",
            },
        ]
    )

    b1 = loc_quoc_gia_va_nguon_thanh_phan(df_buoc_0, cau_hinh_mau)
    assert len(b1) == 3

    b2 = chuan_hoa_cot_va_kieu(b1)
    assert list(b2["country"]) == ["France", "France"]
    assert list(b2["iso3"]) == ["FRA", "FRA"]

    thong_ke_trung: dict[str, int] = {}
    b3 = chuan_hoa_nguon_va_gop(b2, cau_hinh_mau, thong_ke_trung=thong_ke_trung)
    assert thong_ke_trung["so_trung_khoa"] == 1
    assert len(b3) == 1
    assert b3.loc[0, "source"] == "wind"
    assert b3.loc[0, "generation_twh"] == pytest.approx(3.25)

    b4 = trich_xuat_thoi_gian_va_mua(b3, cau_hinh_mau)
    assert b4.loc[0, "season"] == "Winter"
    assert b4.loc[0, "year"] == 2023
    assert b4.loc[0, "month"] == 12

    b5, tk = kiem_tra_bat_thuong_san_luong(
        b4, so_trung_khoa=thong_ke_trung["so_trung_khoa"]
    )
    assert len(b5) == 1
    assert tk["so_trung_khoa"] == 1
    assert tk["so_dong_truoc_loc_am"] == 1


def test_bo_lam_sach_ember_thang_class_va_dunder(
    bang_ember_thang_mau: pd.DataFrame,
    cau_hinh_mau: dict,
    tmp_path: Path,
) -> None:
    """Kiem tra BoLamSachEmberThang: tu_tep_cau_hinh, thong_ke, luu_du_lieu, __repr__, __eq__."""
    duong_dan_yaml = THU_MUC_GOC / "cau_hinh.yaml"
    bo_1 = BoLamSachEmberThang.tu_tep_cau_hinh(duong_dan_yaml)
    bo_2 = BoLamSachEmberThang(cau_hinh_mau)

    assert bo_1 == bo_2
    assert bo_1 != "khong_phai_bo_lam_sach"
    assert "BoLamSachEmberThang" in repr(bo_1)

    df_1 = bo_1.lam_sach(bang_ember_thang_mau)
    df_2 = bo_2.lam_sach(bang_ember_thang_mau)

    pd.testing.assert_frame_equal(df_1, df_2)
    assert bo_1.thong_ke_gan_nhat["so_trung_khoa"] == 1
    assert bo_1.thong_ke() == bo_1.thong_ke_gan_nhat

    tep_luu = tmp_path / "out" / "ember_monthly_clean.csv"
    duong_dan_da_luu = bo_1.luu_du_lieu(df_1, duong_dan_ra=tep_luu)
    assert duong_dan_da_luu == tep_luu
    assert tep_luu.is_file()

    with pytest.raises(LoiDinhDangDuLieu):
        BoLamSachEmberThang("cau_hinh_khong_hop_le")  


def test_cac_ngoai_le_du_lieu_va_cau_hinh(
    bang_ember_thang_mau: pd.DataFrame,
    cau_hinh_mau: dict,
) -> None:
    """Phat dung ngoai le khi du lieu rong, thieu cot, sai cau hinh hoac rong sau loc."""
    with pytest.raises(LoiDuLieuRong):
        kiem_tra_cot_ember_thang(pd.DataFrame(), cau_hinh_mau)

    with pytest.raises(LoiThieuCot):
        lam_sach_ember_thang(pd.DataFrame({"Area": ["Vietnam"]}), cau_hinh_mau)

    cau_hinh_thieu_cot_ra = {
        **cau_hinh_mau,
        "cot": {"ember_thang_goc": cau_hinh_mau["cot"]["ember_thang_goc"]},
    }
    with pytest.raises(LoiDinhDangDuLieu, match="ember_thang_dau_ra"):
        lam_sach_ember_thang(bang_ember_thang_mau, cau_hinh_thieu_cot_ra)

    df_chi_region = pd.DataFrame(
        [
            {
                "Area": "World",
                "ISO 3 code": "WLD",
                "Date": "2020-01-01",
                "Area type": "Region",
                "Electricity source": "Solar",
                "Is aggregated source": False,
                "Generation (TWh)": 10.0,
            }
        ]
    )
    with pytest.raises(LoiDuLieuRong):
        lam_sach_ember_thang(df_chi_region, cau_hinh_mau)


def test_chay_lam_sach_ember_thang_luu_tep(tmp_path: Path) -> None:
    """Kiem tra ham chay_lam_sach_ember_thang doc tu raw va xuat CSV ra interim."""
    thu_muc_raw = tmp_path / "raw"
    thu_muc_interim = tmp_path / "interim"
    thu_muc_raw.mkdir(parents=True, exist_ok=True)

    tep_nguon = thu_muc_raw / "ember_monthly_test.csv"
    tep_nguon.write_bytes(TEP_MONTHLY_MAU.read_bytes())

    cau_hinh_goc = QuanLyCauHinh(THU_MUC_GOC / "cau_hinh.yaml").du_lieu
    cau_hinh_tam = dict(cau_hinh_goc)
    cau_hinh_tam["duong_dan"] = {
        **cau_hinh_goc["duong_dan"],
        "raw": str(thu_muc_raw),
        "interim": str(thu_muc_interim),
    }
    cau_hinh_tam["tep_du_lieu"] = {
        **cau_hinh_goc["tep_du_lieu"],
        "san_luong_dien_theo_thang": "ember_monthly_test.csv",
    }

    tep_yaml = tmp_path / "cau_hinh_test.yaml"
    tep_yaml.write_text(
        yaml.safe_dump(cau_hinh_tam, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )

    tep_ket_qua = chay_lam_sach_ember_thang(tep_yaml)
    assert tep_ket_qua == thu_muc_interim / "ember_monthly_clean.csv"
    assert tep_ket_qua.is_file()

    df_doc_lai = pd.read_csv(tep_ket_qua)
    assert not df_doc_lai.empty
    assert list(df_doc_lai.columns) == cau_hinh_goc["cot"]["ember_thang_dau_ra"]


# -------------------------------------------------------------------


def _tao_bang_wb_mau(cac_dong: list[dict[str, object]]) -> pd.DataFrame:
    """Tao nhanh DataFrame dung 5 cot bat buoc cua World Bank cho kiem thu."""
    return pd.DataFrame(cac_dong)


def test_lam_sach_world_bank_du_lieu_mau_hop_le() -> None:
    """Lam sach tep mau World Bank, khong sua df goc va tra dung 5 cot chuan."""
    df_goc = pd.read_csv(TEP_WB_MAU)
    ban_sao = df_goc.copy(deep=True)
    bo_lam_sach = BoLamSachWorldBank.tu_tep_cau_hinh(TEP_CAU_HINH)

    df_sach_1 = bo_lam_sach.lam_sach(df_goc)
    df_sach_2 = bo_lam_sach.lam_sach(df_goc)

    pd.testing.assert_frame_equal(df_goc, ban_sao)
    pd.testing.assert_frame_equal(df_sach_1, df_sach_2)
    assert list(df_sach_1.columns) == [
        "country",
        "iso3",
        "year",
        "gdp_per_capita_ppp_2021",
        "gdp_tier",
    ]
    assert len(df_sach_1) == 4
    assert pd.api.types.is_integer_dtype(df_sach_1["year"])
    assert pd.api.types.is_float_dtype(df_sach_1["gdp_per_capita_ppp_2021"])

    nhom_theo_iso = dict(zip(df_sach_1["iso3"], df_sach_1["gdp_tier"]))
    assert nhom_theo_iso == {
        "VNM": "Q1_thap",
        "TUR": "Q2_trung_binh_thap",
        "DEU": "Q3_trung_binh_cao",
        "AUT": "Q4_cao",
    }


def test_lam_sach_world_bank_phan_tang_quartile_rieng_tung_nam() -> None:
    """Cung muc GDP 20000 nhung thuoc Q4 nam 2020 va Q1 nam 2024."""
    df_tho = _tao_bang_wb_mau(
        [
            # Nam 2020: VNM (20000) la cao nhat -> Q4_cao
            {
                "countryiso3code": "AAA",
                "country_name": "Nuoc A",
                "indicator_id": "NY.GDP.PCAP.PP.KD",
                "date": 2020,
                "value": 5000.0,
            },
            {
                "countryiso3code": "BBB",
                "country_name": "Nuoc B",
                "indicator_id": "NY.GDP.PCAP.PP.KD",
                "date": 2020,
                "value": 10000.0,
            },
            {
                "countryiso3code": "CCC",
                "country_name": "Nuoc C",
                "indicator_id": "NY.GDP.PCAP.PP.KD",
                "date": 2020,
                "value": 15000.0,
            },
            {
                "countryiso3code": "VNM",
                "country_name": "Viet Nam",
                "indicator_id": "NY.GDP.PCAP.PP.KD",
                "date": 2020,
                "value": 20000.0,
            },
            # Nam 2024: VNM (20000) la thap nhat -> Q1_thap
            {
                "countryiso3code": "VNM",
                "country_name": "Viet Nam",
                "indicator_id": "NY.GDP.PCAP.PP.KD",
                "date": 2024,
                "value": 20000.0,
            },
            {
                "countryiso3code": "AAA",
                "country_name": "Nuoc A",
                "indicator_id": "NY.GDP.PCAP.PP.KD",
                "date": 2024,
                "value": 30000.0,
            },
            {
                "countryiso3code": "BBB",
                "country_name": "Nuoc B",
                "indicator_id": "NY.GDP.PCAP.PP.KD",
                "date": 2024,
                "value": 40000.0,
            },
            {
                "countryiso3code": "CCC",
                "country_name": "Nuoc C",
                "indicator_id": "NY.GDP.PCAP.PP.KD",
                "date": 2024,
                "value": 50000.0,
            },
        ]
    )

    df_sach = lam_sach_world_bank(df_tho, cau_hinh=QuanLyCauHinh(TEP_CAU_HINH))
    vnm_2020 = df_sach[(df_sach["iso3"] == "VNM") & (df_sach["year"] == 2020)]
    vnm_2024 = df_sach[(df_sach["iso3"] == "VNM") & (df_sach["year"] == 2024)]

    assert vnm_2020["gdp_tier"].iloc[0] == "Q4_cao"
    assert vnm_2024["gdp_tier"].iloc[0] == "Q1_thap"


def test_lam_sach_world_bank_xu_ly_khuyet_tat_va_thong_ke_tinh_tay() -> None:
    """Kiem thu bat bien: so sanh thong_ke() voi so lieu tinh tay tung khuyet tat."""
    df_tho = _tao_bang_wb_mau(
        [
            # 1. Hop le, can chuan hoa khoang trang + chu thuong -> danh_muc_chuan_hoa (+1)
            {
                "countryiso3code": " vnm ",
                "country_name": " Viet Nam ",
                "indicator_id": "NY.GDP.PCAP.PP.KD",
                "date": "2024",
                "value": "15000.5",
            },
            # 2. Hop le
            {
                "countryiso3code": "TUR",
                "country_name": "Turkiye",
                "indicator_id": "NY.GDP.PCAP.PP.KD",
                "date": "2024",
                "value": "39000.0",
            },
            # 3. Hop le
            {
                "countryiso3code": "DEU",
                "country_name": "Germany",
                "indicator_id": "NY.GDP.PCAP.PP.KD",
                "date": "2024",
                "value": "63000.0",
            },
            # 4. Hop le
            {
                "countryiso3code": "AUT",
                "country_name": "Austria",
                "indicator_id": "NY.GDP.PCAP.PP.KD",
                "date": "2024",
                "value": "65000.0",
            },
            # 5. Trung khoa (VNM, NY.GDP.PCAP.PP.KD, 2024) -> ban_ghi_trung (+1)
            {
                "countryiso3code": "VNM",
                "country_name": "Viet Nam",
                "indicator_id": "NY.GDP.PCAP.PP.KD",
                "date": "2024",
                "value": "15000.5",
            },
            # 6. Chuoi rong ISO3 -> gia_tri_thieu (+1)
            {
                "countryiso3code": "   ",
                "country_name": "High income",
                "indicator_id": "NY.GDP.PCAP.PP.KD",
                "date": "2024",
                "value": "55000.0",
            },
            # 7. Ma ISO3 sai dinh dang (co so) -> kieu_sai (+1), gia_tri_thieu (+1)
            {
                "countryiso3code": "1A",
                "country_name": "Arab World",
                "indicator_id": "NY.GDP.PCAP.PP.KD",
                "date": "2024",
                "value": "18000.0",
            },
            # 8. GDP thieu -> gia_tri_thieu (+1)
            {
                "countryiso3code": "FRA",
                "country_name": "France",
                "indicator_id": "NY.GDP.PCAP.PP.KD",
                "date": "2024",
                "value": None,
            },
            # 9. GDP sai kieu chuoi -> kieu_sai (+1), gia_tri_thieu (+1)
            {
                "countryiso3code": "ITA",
                "country_name": "Italy",
                "indicator_id": "NY.GDP.PCAP.PP.KD",
                "date": "2024",
                "value": "khong_phai_so",
            },
            # 10. GDP am -> so_dong_gdp_am_hoac_khong (+1)
            {
                "countryiso3code": "ESP",
                "country_name": "Spain",
                "indicator_id": "NY.GDP.PCAP.PP.KD",
                "date": "2024",
                "value": "-120.0",
            },
            # 11. GDP bang 0 -> so_dong_gdp_am_hoac_khong (+1)
            {
                "countryiso3code": "POL",
                "country_name": "Poland",
                "indicator_id": "NY.GDP.PCAP.PP.KD",
                "date": "2024",
                "value": "0",
            },
            # 12. Ngoai khoang nam 2000-2025 -> so_dong_ngoai_khoang_nam (+1)
            {
                "countryiso3code": "JPN",
                "country_name": "Japan",
                "indicator_id": "NY.GDP.PCAP.PP.KD",
                "date": "1999",
                "value": "41000.0",
            },
            # 13. Sai chi so -> so_dong_sai_chi_so_loai (+1)
            {
                "countryiso3code": "USA",
                "country_name": "United States",
                "indicator_id": "SP.POP.TOTL",
                "date": "2024",
                "value": "335000000",
            },
        ]
    )

    bo_lam_sach = BoLamSachWorldBank.tu_tep_cau_hinh(TEP_CAU_HINH)
    df_sach = bo_lam_sach.lam_sach(df_tho)

    assert len(df_sach) == 4
    assert bo_lam_sach.thong_ke() == {
        "gia_tri_thieu": 4,
        "ban_ghi_trung": 1,
        "kieu_sai": 2,
        "danh_muc_chuan_hoa": 1,
    }
    chi_tiet = bo_lam_sach.thong_ke_chi_tiet
    assert chi_tiet["so_dong_vao"] == 13
    assert chi_tiet["so_dong_ra"] == 4
    assert chi_tiet["so_dong_gdp_am_hoac_khong"] == 2
    assert chi_tiet["so_dong_ngoai_khoang_nam"] == 1
    assert chi_tiet["so_dong_sai_chi_so_loai"] == 1


def test_lam_sach_world_bank_trung_bien_va_nam_it_hon_bon_dong() -> None:
    """Phan tang on dinh khi gia tri GDP trung nhau va khi nam co it hon 4 quoc gia."""
    df_tho = _tao_bang_wb_mau(
        [
            # Nam 2021: 4 quoc gia cung GDP 10000 (trung bien qcut)
            {
                "countryiso3code": "AAA",
                "country_name": "Nuoc A",
                "indicator_id": "NY.GDP.PCAP.PP.KD",
                "date": 2021,
                "value": 10000.0,
            },
            {
                "countryiso3code": "BBB",
                "country_name": "Nuoc B",
                "indicator_id": "NY.GDP.PCAP.PP.KD",
                "date": 2021,
                "value": 10000.0,
            },
            {
                "countryiso3code": "CCC",
                "country_name": "Nuoc C",
                "indicator_id": "NY.GDP.PCAP.PP.KD",
                "date": 2021,
                "value": 10000.0,
            },
            {
                "countryiso3code": "DDD",
                "country_name": "Nuoc D",
                "indicator_id": "NY.GDP.PCAP.PP.KD",
                "date": 2021,
                "value": 10000.0,
            },
            # Nam 2022: chi co 2 quoc gia (< 4)
            {
                "countryiso3code": "AAA",
                "country_name": "Nuoc A",
                "indicator_id": "NY.GDP.PCAP.PP.KD",
                "date": 2022,
                "value": 8000.0,
            },
            {
                "countryiso3code": "BBB",
                "country_name": "Nuoc B",
                "indicator_id": "NY.GDP.PCAP.PP.KD",
                "date": 2022,
                "value": 45000.0,
            },
        ]
    )

    bo_lam_sach = BoLamSachWorldBank.tu_tep_cau_hinh(TEP_CAU_HINH)
    df_sach = bo_lam_sach.lam_sach(df_tho)

    assert len(df_sach) == 6
    assert df_sach["gdp_tier"].isna().sum() == 0
    assert set(df_sach["gdp_tier"]).issubset(set(bo_lam_sach.nhan_nhom_gdp))


def test_lam_sach_world_bank_luu_du_lieu_va_phuong_thuc_dac_biet(
    tmp_path: Path,
) -> None:
    """Kiem tra QuanLyCauHinh, __eq__, __repr__, property va luu CSV dau ra."""
    bo_1 = BoLamSachWorldBank.tu_tep_cau_hinh(TEP_CAU_HINH)
    bo_2 = BoLamSachWorldBank(QuanLyCauHinh(TEP_CAU_HINH))

    assert bo_1 == bo_2
    assert "BoLamSachWorldBank" in repr(bo_1)
    assert bo_1.nhan_nhom_gdp == [
        "Q1_thap",
        "Q2_trung_binh_thap",
        "Q3_trung_binh_cao",
        "Q4_cao",
    ]

    df_sach = bo_1.lam_sach(pd.read_csv(TEP_WB_MAU))
    tep_ra = tmp_path / "world_bank_clean.csv"
    ket_qua_luu = bo_1.luu_du_lieu(df_sach, duong_dan_ra=tep_ra)

    assert ket_qua_luu == tep_ra
    assert tep_ra.is_file()
    df_doc_lai = pd.read_csv(tep_ra)
    assert list(df_doc_lai.columns) == [
        "country",
        "iso3",
        "year",
        "gdp_per_capita_ppp_2021",
        "gdp_tier",
    ]
    assert len(df_doc_lai) == 4


def test_lam_sach_world_bank_bang_rong() -> None:
    """Ca bien 1: phat LoiDuLieuRong khi truyen DataFrame rong."""
    df_rong = pd.DataFrame(
        columns=["countryiso3code", "country_name", "indicator_id", "date", "value"]
    )
    with pytest.raises(LoiDuLieuRong):
        lam_sach_world_bank(df_rong, cau_hinh=QuanLyCauHinh(TEP_CAU_HINH))


def test_lam_sach_world_bank_thieu_cot_bat_buoc() -> None:
    """Ca bien 2: phat LoiThieuCot khi thieu mot cot bat buoc (value)."""
    df_thieu = pd.read_csv(TEP_WB_MAU).drop(columns=["value"])
    with pytest.raises(LoiThieuCot, match="value"):
        lam_sach_world_bank(df_thieu, cau_hinh=QuanLyCauHinh(TEP_CAU_HINH))


def test_lam_sach_world_bank_cot_toan_gia_tri_thieu() -> None:
    """Ca bien 3: phat LoiDinhDangDuLieu khi cot value hoac date toan gia tri thieu."""
    cau_hinh = QuanLyCauHinh(TEP_CAU_HINH)

    df_thieu_value = pd.read_csv(TEP_WB_MAU)
    df_thieu_value["value"] = pd.NA
    with pytest.raises(LoiDinhDangDuLieu, match="value"):
        lam_sach_world_bank(df_thieu_value, cau_hinh=cau_hinh)

    df_sai_date = pd.read_csv(TEP_WB_MAU)
    df_sai_date["date"] = "khong_phai_nam"
    with pytest.raises(LoiDinhDangDuLieu, match="date"):
        lam_sach_world_bank(df_sai_date, cau_hinh=cau_hinh)


def test_lam_sach_world_bank_het_du_lieu_sau_loc() -> None:
    """Phat LoiDuLieuRong khi moi dong deu bi loai do ngoai khoang nam hoac GDP <= 0."""
    df_ngoai_nam = _tao_bang_wb_mau(
        [
            {
                "countryiso3code": "VNM",
                "country_name": "Viet Nam",
                "indicator_id": "NY.GDP.PCAP.PP.KD",
                "date": 1995,
                "value": 4500.0,
            }
        ]
    )
    with pytest.raises(LoiDuLieuRong):
        lam_sach_world_bank(df_ngoai_nam, cau_hinh=QuanLyCauHinh(TEP_CAU_HINH))
