"""Bo kiem thu cho chuc nang lam sach va chuan hoa du lieu Ember Monthly."""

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

from src.co_cau_dien_gdp.cau_hinh import QuanLyCauHinh  # noqa: E402
from src.co_cau_dien_gdp.lam_sach_ember_thang import (  # noqa: E402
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
from src.co_cau_dien_gdp.lop_co_so import (  
    LoiDinhDangDuLieu,
    LoiDuLieuRong,
    LoiThieuCot,
)

THU_MUC_MAU = Path(__file__).resolve().parent / "du_lieu_mau"
TEP_MONTHLY_MAU = THU_MUC_MAU / "ember_monthly_mau.csv"


@pytest.fixture
def cau_hinh_mau() -> dict:
    """Doc cau hinh chuan tu cau_hinh.yaml."""
    return QuanLyCauHinh(THU_MUC_GOC / "cau_hinh.yaml").du_lieu


@pytest.fixture
def bang_ember_thang_mau() -> pd.DataFrame:
    """Tao DataFrame Ember Monthly tong hop da dang tinh huong kiem thu."""
    return pd.DataFrame(
        [
            # 1 & 2: Gio tren bo + ngoai khoi -> gop thanh 'wind' = 0.50 (Summer)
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
            # 2b: Ban ghi trung lap hoan toan ve (iso3, date, source) -> bi loai, khong nhan doi
            {
                "Area": "Belgium",
                "ISO 3 code": "BEL",
                "Date": "2020-07-01",
                "Area type": "Country or economy",
                "Electricity source": "Offshore wind",
                "Is aggregated source": False,
                "Generation (TWh)": 0.20,
            },
            # 3: Hard coal bi gan Is aggregated=True van phai duoc giu lai -> 'coal'
            {
                "Area": "Germany",
                "ISO 3 code": "DEU",
                "Date": "2021-01-01",
                "Area type": "Country or economy",
                "Electricity source": "Hard coal",
                "Is aggregated source": True,
                "Generation (TWh)": 12.5,
            },
            # 4: Dong tong hop chung (Total generation) -> bi loai
            {
                "Area": "Germany",
                "ISO 3 code": "DEU",
                "Date": "2021-01-01",
                "Area type": "Country or economy",
                "Electricity source": "Total generation",
                "Is aggregated source": True,
                "Generation (TWh)": 50.0,
            },
            # 5: Khu vuc Region -> bi loai
            {
                "Area": "Europe",
                "ISO 3 code": "EUR",
                "Date": "2021-01-01",
                "Area type": "Region",
                "Electricity source": "Solar",
                "Is aggregated source": False,
                "Generation (TWh)": 100.0,
            },
            # 6: Net imports am -> hop le, phai giu lai
            {
                "Area": "Austria",
                "ISO 3 code": "AUT",
                "Date": "2022-04-01",
                "Area type": "Country or economy",
                "Electricity source": "Net imports",
                "Is aggregated source": False,
                "Generation (TWh)": -1.25,
            },
            # 7: Nguon phat dien am bat thuong -> bi loai va ghi thong ke
            {
                "Area": "Austria",
                "ISO 3 code": "AUT",
                "Date": "2022-04-01",
                "Area type": "Country or economy",
                "Electricity source": "Solar",
                "Is aggregated source": False,
                "Generation (TWh)": -0.4,
            },
            # 8: Nam ngoai khoang [2010, 2025] -> bi loai
            {
                "Area": "Vietnam",
                "ISO 3 code": "VNM",
                "Date": "2008-10-01",
                "Area type": "Country or economy",
                "Electricity source": "Hydro",
                "Is aggregated source": False,
                "Generation (TWh)": 2.1,
            },
            # 9: ISO 3 code bi thieu (None/NaN) -> khong bi ep thanh "NAN" va bi loai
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

    # Khong sua doi bang dau vao
    pd.testing.assert_frame_equal(bang_ember_thang_mau, ban_sao_goc)

    # Dung thu tu cot dau ra trong cau_hinh.yaml
    assert list(ket_qua.columns) == cau_hinh_mau["cot"]["ember_thang_dau_ra"]
    assert len(ket_qua) == 3
    assert "NAN" not in set(ket_qua["iso3"])

    # Kiem tra tung ban ghi dau ra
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

    # Kiem tra thong ke trung khoa va bat thuong am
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

    # Trung khoa goc bi dem va loai truoc khi cong gop -> van la 3.25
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
        BoLamSachEmberThang("cau_hinh_khong_hop_le")  # type: ignore[arg-type]


def test_cac_ngoai_le_du_lieu_va_cau_hinh(
    bang_ember_thang_mau: pd.DataFrame,
    cau_hinh_mau: dict,
) -> None:
    """Phat dung ngoai le khi du lieu rong, thieu cot, sai cau hinh hoac rong sau loc."""
    with pytest.raises(LoiDuLieuRong):
        kiem_tra_cot_ember_thang(pd.DataFrame(), cau_hinh_mau)

    with pytest.raises(LoiThieuCot):
        lam_sach_ember_thang(pd.DataFrame({"Area": ["Vietnam"]}), cau_hinh_mau)

    # Thieu danh sach cot.ember_thang_dau_ra trong cau hinh -> LoiDinhDangDuLieu
    cau_hinh_thieu_cot_ra = {
        **cau_hinh_mau,
        "cot": {"ember_thang_goc": cau_hinh_mau["cot"]["ember_thang_goc"]},
    }
    with pytest.raises(LoiDinhDangDuLieu, match="ember_thang_dau_ra"):
        lam_sach_ember_thang(bang_ember_thang_mau, cau_hinh_thieu_cot_ra)

    # Du lieu dau vao hop le cot nhung bi loc het vi la Region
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