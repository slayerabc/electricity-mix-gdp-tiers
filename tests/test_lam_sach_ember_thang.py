"""Bo kiem thu cho chuc nang lam sach va chuan hoa du lieu Ember Monthly."""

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
from co_cau_dien_gdp.lam_sach_ember_thang import (
    BoLamSachEmberThang,
    chay_lam_sach_ember_thang,
    lam_sach_ember_thang,
)
from co_cau_dien_gdp.lop_co_so import (
    LoiDinhDangDuLieu,
    LoiDuLieuRong,
    LoiThieuCot,
)

THU_MUC_MAU = Path(__file__).resolve().parent / "du_lieu_mau"
TEP_MONTHLY_MAU = THU_MUC_MAU / "ember_monthly_mau.csv"
GIOI_HAN_KICH_THUOC_MAU_BYTES = 100 * 1024


@pytest.fixture
def cau_hinh_mau() -> dict:
    """Doc cau hinh chuan tu cau_hinh.yaml."""
    return copy.deepcopy(QuanLyCauHinh(THU_MUC_GOC / "cau_hinh.yaml").du_lieu)


@pytest.fixture
def bang_ember_thang_mau() -> pd.DataFrame:
    """Tao DataFrame Ember Monthly tong hop da dang tinh huong kiem thu."""
    return pd.DataFrame(
        [
            {
                "Area": "  Belgium  ",
                "ISO 3 code": "bel",
                "Date": "2020-07-01",
                "Area type": "Country or economy",
                "Electricity source": "Onshore wind",
                "Is aggregated source": False,
                "Generation (TWh)": "0.30",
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
                "Generation (TWh)": 12.5,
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


def test_lam_sach_ember_thang_truong_hop_thuong(
    bang_ember_thang_mau: pd.DataFrame,
    cau_hinh_mau: dict,
) -> None:
    """Kiem tra toan bo pipeline lam sach, tinh bat bien df va tinh tai lap."""
    ban_sao_goc = bang_ember_thang_mau.copy(deep=True)
    ket_qua_1 = lam_sach_ember_thang(bang_ember_thang_mau, cau_hinh_mau)
    ket_qua_2 = lam_sach_ember_thang(bang_ember_thang_mau, cau_hinh_mau)

    pd.testing.assert_frame_equal(bang_ember_thang_mau, ban_sao_goc)
    pd.testing.assert_frame_equal(ket_qua_1, ket_qua_2)

    assert list(ket_qua_1.columns) == cau_hinh_mau["cot"]["ember_thang_dau_ra"]
    assert len(ket_qua_1) == 3
    assert "NAN" not in set(ket_qua_1["iso3"])

    dong_bel = ket_qua_1[ket_qua_1["iso3"] == "BEL"].iloc[0]
    assert dong_bel["country"] == "Belgium"
    assert dong_bel["source"] == "wind"
    assert dong_bel["season"] == "Summer"
    assert dong_bel["year"] == 2020
    assert dong_bel["month"] == 7
    assert dong_bel["generation_twh"] == pytest.approx(0.5)

    dong_deu = ket_qua_1[ket_qua_1["iso3"] == "DEU"].iloc[0]
    assert dong_deu["source"] == "coal"
    assert dong_deu["season"] == "Winter"
    assert dong_deu["generation_twh"] == pytest.approx(12.5)

    dong_aut = ket_qua_1[ket_qua_1["iso3"] == "AUT"].iloc[0]
    assert dong_aut["source"] == "net_imports"
    assert dong_aut["season"] == "Spring"
    assert dong_aut["generation_twh"] == pytest.approx(-1.25)


def test_lam_sach_ember_thang_tren_tep_mau_csv(cau_hinh_mau: dict) -> None:
    """Chay lam sach tren tep ember_monthly_mau.csv (< 100 KB), khong sua tep goc."""
    assert TEP_MONTHLY_MAU.is_file()
    assert TEP_MONTHLY_MAU.stat().st_size < GIOI_HAN_KICH_THUOC_MAU_BYTES

    ma_bam_truoc = hashlib.sha256(TEP_MONTHLY_MAU.read_bytes()).hexdigest()
    df_tho = pd.read_csv(TEP_MONTHLY_MAU)

    ket_qua = lam_sach_ember_thang(df_tho, cau_hinh_mau)
    ma_bam_sau = hashlib.sha256(TEP_MONTHLY_MAU.read_bytes()).hexdigest()

    assert ma_bam_truoc == ma_bam_sau
    assert not ket_qua.empty
    assert list(ket_qua.columns) == cau_hinh_mau["cot"]["ember_thang_dau_ra"]


def test_lam_sach_ember_thang_bang_rong(cau_hinh_mau: dict) -> None:
    """Ca bien 1: bang dau vao rong phai phat ngoai le LoiDuLieuRong."""
    with pytest.raises(LoiDuLieuRong):
        lam_sach_ember_thang(pd.DataFrame(), cau_hinh_mau)


def test_lam_sach_ember_thang_thieu_cot_bat_buoc(
    bang_ember_thang_mau: pd.DataFrame,
    cau_hinh_mau: dict,
) -> None:
    """Ca bien 2: bang thieu mot cot bat buoc phai phat ngoai le LoiThieuCot."""
    df_thieu_cot = bang_ember_thang_mau.drop(columns=["Date"])
    with pytest.raises(LoiThieuCot, match="Date"):
        lam_sach_ember_thang(df_thieu_cot, cau_hinh_mau)


def test_lam_sach_ember_thang_cot_date_toan_gia_tri_thieu(
    bang_ember_thang_mau: pd.DataFrame,
    cau_hinh_mau: dict,
) -> None:
    """Ca bien 3a: cot Date toan gia tri thieu/sai phai phat LoiDinhDangDuLieu."""
    df_date_rong = bang_ember_thang_mau.copy()
    df_date_rong["Date"] = None
    with pytest.raises(LoiDinhDangDuLieu, match="Date"):
        lam_sach_ember_thang(df_date_rong, cau_hinh_mau)


def test_lam_sach_ember_thang_cot_san_luong_toan_gia_tri_thieu(
    bang_ember_thang_mau: pd.DataFrame,
    cau_hinh_mau: dict,
) -> None:
    """Ca bien 3b: cot Generation (TWh) toan gia tri thieu phat LoiDinhDangDuLieu."""
    df_gen_rong = bang_ember_thang_mau.copy()
    df_gen_rong["Generation (TWh)"] = None
    with pytest.raises(LoiDinhDangDuLieu, match="Generation"):
        lam_sach_ember_thang(df_gen_rong, cau_hinh_mau)


def test_lam_sach_ember_thang_rong_sau_khi_loc(cau_hinh_mau: dict) -> None:
    """Bang chi gom dong Region (khong con du lieu sau loc) phat LoiDuLieuRong."""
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


def test_thong_ke_bat_bien_tinh_tay(cau_hinh_mau: dict) -> None:
    """Kiem thu bat bien: doi chieu 4 khoa thong_ke() voi dap so tinh tay."""
    # Tap mau nho 9 dong voi dap so tinh tay ro rang:
    # 1. BEL Onshore wind 1.0 -> hop le, doi ten "Onshore wind" -> "wind" (chuan hoa +1)
    # 2. BEL Onshore wind 1.0 -> trung khoa voi dong 1 (ban_ghi_trung = 1)
    # 3. BEL solar 2.0        -> hop le, da la "solar" (chuan hoa +0)
    # 4. FRA ISO3 "123"       -> kieu_sai +1 (ISO3 sai) -> thanh NA -> gia_tri_thieu +1
    # 5. FRA Date "sai-ngay"  -> kieu_sai +1 (Date sai) -> thanh NA -> gia_tri_thieu +1
    # 6. FRA Gen "abc"        -> kieu_sai +1 (Gen sai)  -> thanh NA -> gia_tri_thieu +1
    # 7. DEU ISO3 None        -> thieu gia tri goc      -> gia_tri_thieu +1
    # 8. AUT Solar -0.5       -> san luong am bat thuong (so_dong_phat_am_loai = 1,
    #                            chuan hoa "Solar" -> "solar" +1 truoc khi loc am)
    # 9. EUR Region           -> loai theo khu vuc (so_dong_khu_vuc_loai = 1)
    df_mau = pd.DataFrame(
        [
            {
                "Area": "Belgium",
                "ISO 3 code": "BEL",
                "Date": "2022-06-01",
                "Area type": "Country or economy",
                "Electricity source": "Onshore wind",
                "Is aggregated source": False,
                "Generation (TWh)": 1.0,
            },
            {
                "Area": "Belgium",
                "ISO 3 code": "BEL",
                "Date": "2022-06-01",
                "Area type": "Country or economy",
                "Electricity source": "Onshore wind",
                "Is aggregated source": False,
                "Generation (TWh)": 1.0,
            },
            {
                "Area": "Belgium",
                "ISO 3 code": "BEL",
                "Date": "2022-06-01",
                "Area type": "Country or economy",
                "Electricity source": "solar",
                "Is aggregated source": False,
                "Generation (TWh)": 2.0,
            },
            {
                "Area": "France",
                "ISO 3 code": "123",
                "Date": "2022-06-01",
                "Area type": "Country or economy",
                "Electricity source": "Solar",
                "Is aggregated source": False,
                "Generation (TWh)": 3.0,
            },
            {
                "Area": "France",
                "ISO 3 code": "FRA",
                "Date": "sai-ngay",
                "Area type": "Country or economy",
                "Electricity source": "Solar",
                "Is aggregated source": False,
                "Generation (TWh)": 3.0,
            },
            {
                "Area": "France",
                "ISO 3 code": "FRA",
                "Date": "2022-06-01",
                "Area type": "Country or economy",
                "Electricity source": "Solar",
                "Is aggregated source": False,
                "Generation (TWh)": "abc",
            },
            {
                "Area": "Germany",
                "ISO 3 code": None,
                "Date": "2022-06-01",
                "Area type": "Country or economy",
                "Electricity source": "Hydro",
                "Is aggregated source": False,
                "Generation (TWh)": 4.0,
            },
            {
                "Area": "Austria",
                "ISO 3 code": "AUT",
                "Date": "2022-06-01",
                "Area type": "Country or economy",
                "Electricity source": "Solar",
                "Is aggregated source": False,
                "Generation (TWh)": -0.5,
            },
            {
                "Area": "Europe",
                "ISO 3 code": "EUR",
                "Date": "2022-06-01",
                "Area type": "Region",
                "Electricity source": "Solar",
                "Is aggregated source": False,
                "Generation (TWh)": 99.0,
            },
        ]
    )

    bo = BoLamSachEmberThang(cau_hinh_mau)
    ket_qua = bo.lam_sach(df_mau)

    assert len(ket_qua) == 2
    assert bo.thong_ke() == {
        "gia_tri_thieu": 4,
        "ban_ghi_trung": 1,
        "kieu_sai": 3,
        "danh_muc_chuan_hoa": 2,
    }
    chi_tiet = bo.thong_ke_chi_tiet
    assert chi_tiet["so_dong_vao"] == 9
    assert chi_tiet["so_dong_ra"] == 2
    assert chi_tiet["so_dong_khu_vuc_loai"] == 1
    assert chi_tiet["so_dong_phat_am_loai"] == 1


def test_bo_lam_sach_ember_thang_dunder_va_luu_du_lieu(
    bang_ember_thang_mau: pd.DataFrame,
    cau_hinh_mau: dict,
    tmp_path: Path,
) -> None:
    """Kiem tra tu_tep_cau_hinh, __repr__, __eq__, gioi_han_nam va luu_du_lieu."""
    duong_dan_yaml = THU_MUC_GOC / "cau_hinh.yaml"
    bo_1 = BoLamSachEmberThang.tu_tep_cau_hinh(duong_dan_yaml)
    bo_2 = BoLamSachEmberThang(cau_hinh_mau)

    assert bo_1 == bo_2
    assert bo_1 != "khong_phai_bo_lam_sach"
    assert "BoLamSachEmberThang" in repr(bo_1)

    cau_hinh_khac = copy.deepcopy(cau_hinh_mau)
    cau_hinh_khac["phan_tich"]["nguon_tong_hop_trung"]["solar"] = [
        "utility solar",
        "rooftop solar",
    ]
    assert bo_1 != BoLamSachEmberThang(cau_hinh_khac)

    df_loc_nam = bo_1.lam_sach(bang_ember_thang_mau, gioi_han_nam=True)
    df_khong_loc_nam = bo_2.lam_sach(bang_ember_thang_mau, gioi_han_nam=False)
    assert "VNM" not in set(df_loc_nam["iso3"])
    assert "VNM" in set(df_khong_loc_nam["iso3"])

    # Dam bao property tra ve ban sao, khong lam thay doi trang thai noi bo
    ban_sao_tk = bo_1.thong_ke_gan_nhat
    ban_sao_tk["ban_ghi_trung"] = 999
    assert bo_1.thong_ke_chi_tiet["ban_ghi_trung"] == 1
    assert bo_1.thong_ke() == {
        "gia_tri_thieu": 1,
        "ban_ghi_trung": 1,
        "kieu_sai": 0,
        "danh_muc_chuan_hoa": 5,
    }

    tep_luu = tmp_path / "out" / "ember_monthly_clean.csv"
    duong_dan_da_luu = bo_1.luu_du_lieu(df_loc_nam, duong_dan_ra=tep_luu)
    assert duong_dan_da_luu == tep_luu
    assert tep_luu.is_file()

    with pytest.raises(LoiDuLieuRong):
        bo_1.luu_du_lieu(pd.DataFrame(), duong_dan_ra=tep_luu)

    with pytest.raises(LoiThieuCot):
        bo_1.luu_du_lieu(df_loc_nam.drop(columns=["season"]), duong_dan_ra=tep_luu)


def test_bo_lam_sach_ember_thang_nguon_tong_hop_trung(cau_hinh_mau: dict) -> None:
    """Khi tat loc Is aggregated: bo cha neu co con, giu cha neu khong co con."""
    cfg = copy.deepcopy(cau_hinh_mau)
    cfg["doc_du_lieu"]["ember_chi_lay_nguon_thanh_phan"] = False

    df = pd.DataFrame(
        [
            # DEU co ca Wind (cha) va Onshore/Offshore (con) -> bo Wind, tong = 18.0
            {
                "Area": "Germany",
                "ISO 3 code": "DEU",
                "Date": "2024-01-01",
                "Area type": "Country or economy",
                "Electricity source": "Onshore wind",
                "Is aggregated source": False,
                "Generation (TWh)": 15.0,
            },
            {
                "Area": "Germany",
                "ISO 3 code": "DEU",
                "Date": "2024-01-01",
                "Area type": "Country or economy",
                "Electricity source": "Offshore wind",
                "Is aggregated source": False,
                "Generation (TWh)": 3.0,
            },
            {
                "Area": "Germany",
                "ISO 3 code": "DEU",
                "Date": "2024-01-01",
                "Area type": "Country or economy",
                "Electricity source": "Wind",
                "Is aggregated source": True,
                "Generation (TWh)": 18.0,
            },
            # VNM chi co Wind (cha), khong co con -> giu lai Wind = 2.5
            {
                "Area": "Vietnam",
                "ISO 3 code": "VNM",
                "Date": "2024-01-01",
                "Area type": "Country or economy",
                "Electricity source": "Wind",
                "Is aggregated source": True,
                "Generation (TWh)": 2.5,
            },
        ]
    )

    bo = BoLamSachEmberThang(cfg)
    ket_qua = bo.lam_sach(df)

    deu_wind = ket_qua[ket_qua["iso3"] == "DEU"]["generation_twh"].iloc[0]
    vnm_wind = ket_qua[ket_qua["iso3"] == "VNM"]["generation_twh"].iloc[0]
    assert deu_wind == pytest.approx(18.0)
    assert vnm_wind == pytest.approx(2.5)
    assert bo.thong_ke_chi_tiet["so_dong_nguon_tong_hop_bo"] == 1


def test_kiem_tra_nhat_quan_doi_chieu_total_generation(cau_hinh_mau: dict) -> None:
    """Doi chieu Total generation voi tong thanh phan noi dia (bo qua net_imports)."""
    df = pd.DataFrame(
        [
            {
                "Area": "Germany",
                "ISO 3 code": "DEU",
                "Date": "2024-01-01",
                "Area type": "Country or economy",
                "Electricity source": "Solar",
                "Is aggregated source": False,
                "Generation (TWh)": 4.0,
            },
            {
                "Area": "Germany",
                "ISO 3 code": "DEU",
                "Date": "2024-01-01",
                "Area type": "Country or economy",
                "Electricity source": "Gas",
                "Is aggregated source": False,
                "Generation (TWh)": 6.0,
            },
            {
                "Area": "Germany",
                "ISO 3 code": "DEU",
                "Date": "2024-01-01",
                "Area type": "Country or economy",
                "Electricity source": "Net imports",
                "Is aggregated source": False,
                "Generation (TWh)": -1.5,
            },
            {
                "Area": "Germany",
                "ISO 3 code": "DEU",
                "Date": "2024-01-01",
                "Area type": "Country or economy",
                "Electricity source": "Total generation",
                "Is aggregated source": True,
                "Generation (TWh)": 10.02,
            },
        ]
    )

    bo = BoLamSachEmberThang(cau_hinh_mau)
    df_sach = bo.lam_sach(df)

    doi_chieu = bo.bang_doi_chieu_gan_nhat
    assert len(doi_chieu) == 1
    assert bool(doi_chieu.loc[0, "khop"]) is True
    assert doi_chieu.loc[0, "tong_thanh_phan_twh"] == pytest.approx(10.0)
    assert doi_chieu.loc[0, "chenh_lech_twh"] == pytest.approx(0.02)

    doi_chieu_chat = bo.kiem_tra_nhat_quan(df, df_sach, nguong_lech_twh=0.01)
    assert bool(doi_chieu_chat.loc[0, "khop"]) is False


def test_bo_lam_sach_ember_thang_cau_hinh_khong_hop_le(cau_hinh_mau: dict) -> None:
    """Phat LoiDinhDangDuLieu khi cau hinh sai kieu hoac thieu tham so bat buoc."""
    with pytest.raises(LoiDinhDangDuLieu):
        BoLamSachEmberThang("cau_hinh_khong_hop_le")  # type: ignore[arg-type]

    cfg_thieu_trung = copy.deepcopy(cau_hinh_mau)
    del cfg_thieu_trung["phan_tich"]["nguon_tong_hop_trung"]
    with pytest.raises(LoiDinhDangDuLieu, match="nguon_tong_hop_trung"):
        BoLamSachEmberThang(cfg_thieu_trung)

    cfg_trung_rong = copy.deepcopy(cau_hinh_mau)
    cfg_trung_rong["phan_tich"]["nguon_tong_hop_trung"]["wind"] = []
    with pytest.raises(LoiDinhDangDuLieu, match="nguon_tong_hop_trung"):
        BoLamSachEmberThang(cfg_trung_rong)

    cfg_thieu_cot_ra = copy.deepcopy(cau_hinh_mau)
    del cfg_thieu_cot_ra["cot"]["ember_thang_dau_ra"]
    with pytest.raises(LoiDinhDangDuLieu, match="ember_thang_dau_ra"):
        BoLamSachEmberThang(cfg_thieu_cot_ra)

    cfg_thieu_co_loc = copy.deepcopy(cau_hinh_mau)
    del cfg_thieu_co_loc["doc_du_lieu"]["ember_chi_lay_nguon_thanh_phan"]
    with pytest.raises(LoiDinhDangDuLieu, match="ember_chi_lay_nguon_thanh_phan"):
        BoLamSachEmberThang(cfg_thieu_co_loc)

    cfg_nam_sai = copy.deepcopy(cau_hinh_mau)
    cfg_nam_sai["phan_tich"]["nam_bat_dau_theo_thang"] = 2030
    with pytest.raises(LoiDinhDangDuLieu, match="Khoang nam"):
        BoLamSachEmberThang(cfg_nam_sai)


def test_chay_lam_sach_ember_thang_luu_tep_interim(tmp_path: Path) -> None:
    """Kiem tra chay_lam_sach_ember_thang doc tu raw va xuat CSV ra interim."""
    thu_muc_raw = tmp_path / "raw"
    thu_muc_interim = tmp_path / "interim"
    thu_muc_raw.mkdir(parents=True, exist_ok=True)

    tep_nguon = thu_muc_raw / "ember_monthly_test.csv"
    tep_nguon.write_bytes(TEP_MONTHLY_MAU.read_bytes())

    cau_hinh_goc = QuanLyCauHinh(THU_MUC_GOC / "cau_hinh.yaml").du_lieu
    cau_hinh_tam = copy.deepcopy(cau_hinh_goc)
    cau_hinh_tam["duong_dan"]["raw"] = str(thu_muc_raw)
    cau_hinh_tam["duong_dan"]["interim"] = str(thu_muc_interim)
    cau_hinh_tam["tep_du_lieu"]["san_luong_dien_theo_thang"] = "ember_monthly_test.csv"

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