"""Bo kiem thu offline cho module lam sach va phan tang du lieu World Bank."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

THU_MUC_GOC = Path(__file__).resolve().parents[1]
THU_MUC_SRC = THU_MUC_GOC / "src"
if str(THU_MUC_SRC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_SRC))

from co_cau_dien_gdp.cau_hinh import QuanLyCauHinh  # noqa: E402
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
TEP_WB_MAU = Path(__file__).resolve().parent / "du_lieu_mau" / "wb_gdp_bo_dem_mau.csv"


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
