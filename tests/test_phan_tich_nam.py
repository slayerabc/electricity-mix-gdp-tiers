"""Kiem thu don vi cho phan_tich_nam.py va bieu_do_nam.py (chay offline)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.co_cau_dien_gdp.bieu_do_nam import VeBieuDoNam, ve_bieu_do_nam
from src.co_cau_dien_gdp.lop_co_so import (
    LoiDinhDangDuLieu,
    LoiDuLieuRong,
    LoiThieuCot,
)
from src.co_cau_dien_gdp.phan_tich_nam import (
    PhanTichXuHuongNam,
    phan_tich_xu_huong_nam,
)


def _tao_cau_hinh_mau(tmp_path: Path) -> dict[str, object]:
    """Tao tu dien cau hinh toi thieu cho kiem thu offline."""
    return {
        "duong_dan": {"ket_qua": str(tmp_path / "ket_qua")},
        "phan_tich": {"nam_bat_dau": 2000, "nam_ket_thuc": 2025},
        "bieu_do": {"dpi": 150},
    }


def _tao_df_nam_mau() -> pd.DataFrame:
    """Tao bang du lieu gia lap 3 quoc gia trong 2 nam (2000 va 2025)."""
    # Nam 2000: Nuoc A (nho, 90% RE), Nuoc B (lon, 10% RE), Nuoc C (hat nhan, 20% RE)
    # Nam 2025: RE tang manh o ca 3 nuoc
    return pd.DataFrame(
        [
            {
                "country": "Nuoc A",
                "iso3": "AAA",
                "Year": 2000,
                "hydro": 8.0,
                "wind": 1.0,
                "solar": 0.0,
                "nuclear": 0.0,
                "bioenergy": 0.0,
                "other_renewables": 0.0,
                "Renewable Generation": 9.0,
                "Fossil Generation": 1.0,
                "Total Generation": 10.0,
                "Renewable Share": 90.0,
                "Fossil Share": 10.0,
                "Hydro Share": 80.0,
                "Wind Share": 10.0,
                "Solar Share": 0.0,
            },
            {
                "country": "Nuoc B",
                "iso3": "BBB",
                "Year": 2000,
                "hydro": 4.0,
                "wind": 4.0,
                "solar": 0.0,
                "nuclear": 0.0,
                "bioenergy": 0.0,
                "other_renewables": 0.0,
                "Renewable Generation": 8.0,
                "Fossil Generation": 72.0,
                "Total Generation": 80.0,
                "Renewable Share": 10.0,
                "Fossil Share": 90.0,
                "Hydro Share": 5.0,
                "Wind Share": 5.0,
                "Solar Share": 0.0,
            },
            {
                "country": "Nuoc C",
                "iso3": "CCC",
                "Year": 2000,
                "hydro": 1.0,
                "wind": 0.0,
                "solar": 0.0,
                "nuclear": 8.0,
                "bioenergy": 1.0,
                "other_renewables": 0.0,
                "Renewable Generation": 2.0,
                "Fossil Generation": 0.0,
                "Total Generation": 10.0,
                "Renewable Share": 20.0,
                "Fossil Share": 0.0,
                "Hydro Share": 10.0,
                "Wind Share": 0.0,
                "Solar Share": 0.0,
            },
            {
                "country": "Nuoc A",
                "iso3": "AAA",
                "Year": 2025,
                "hydro": 7.0,
                "wind": 2.0,
                "solar": 0.5,
                "nuclear": 0.0,
                "bioenergy": 0.0,
                "other_renewables": 0.0,
                "Renewable Generation": 9.5,
                "Fossil Generation": 0.5,
                "Total Generation": 10.0,
                "Renewable Share": 95.0,
                "Fossil Share": 5.0,
                "Hydro Share": 70.0,
                "Wind Share": 20.0,
                "Solar Share": 5.0,
            },
            {
                "country": "Nuoc B",
                "iso3": "BBB",
                "Year": 2025,
                "hydro": 5.0,
                "wind": 35.0,
                "solar": 16.0,
                "nuclear": 0.0,
                "bioenergy": 0.0,
                "other_renewables": 0.0,
                "Renewable Generation": 56.0,
                "Fossil Generation": 24.0,
                "Total Generation": 80.0,
                "Renewable Share": 70.0,
                "Fossil Share": 30.0,
                "Hydro Share": 6.25,
                "Wind Share": 43.75,
                "Solar Share": 20.0,
            },
            {
                "country": "Nuoc C",
                "iso3": "CCC",
                "Year": 2025,
                "hydro": 1.5,
                "wind": 1.0,
                "solar": 0.5,
                "nuclear": 6.0,
                "bioenergy": 1.0,
                "other_renewables": 0.0,
                "Renewable Generation": 4.0,
                "Fossil Generation": 0.0,
                "Total Generation": 10.0,
                "Renewable Share": 40.0,
                "Fossil Share": 0.0,
                "Hydro Share": 15.0,
                "Wind Share": 10.0,
                "Solar Share": 5.0,
            },
        ]
    )


def test_phan_tich_nam_bat_bien_tinh_tay(tmp_path: Path) -> None:
    """So sanh ket qua thong ke hai cach voi so lieu tinh tay tren du lieu mau."""
    cfg = _tao_cau_hinh_mau(tmp_path)
    df = _tao_df_nam_mau()
    bo_pt = PhanTichXuHuongNam(df, cau_hinh=cfg)

    bang_nam = bo_pt.thong_ke_co_cau_theo_nam()
    nam_2000 = bang_nam[bang_nam["Year"] == 2000].iloc[0]

    # Nam 2000: tong_san_luong = 10 + 80 + 10 = 100 TWh
    # RE khu vuc = (9 + 8 + 2) / 100 = 19%; RE trung vi quoc gia = median([90, 10, 20]) = 20%
    assert nam_2000["tong_san_luong_twh"] == pytest.approx(100.0)
    assert nam_2000["ty_trong_tai_tao_khu_vuc_pct"] == pytest.approx(19.0)
    assert nam_2000["trung_vi_tai_tao_quoc_gia_pct"] == pytest.approx(20.0)
    assert nam_2000["trung_binh_tai_tao_quoc_gia_pct"] == pytest.approx(40.0)
    assert nam_2000["ty_trong_hoa_thach_khu_vuc_pct"] == pytest.approx(73.0)
    assert nam_2000["ty_trong_hat_nhan_khu_vuc_pct"] == pytest.approx(8.0)

    # Tong 4 nguon chinh (13 + 5 + 0 + 73 = 91%) va phan con lai = 9% (8% hat nhan + 1% bio)
    assert nam_2000["tong_4_nguon_chinh_pct"] == pytest.approx(91.0)
    assert nam_2000["phan_con_lai_pct"] == pytest.approx(9.0)


def test_phan_tich_nam_dich_chuyen_va_bien_dong(tmp_path: Path) -> None:
    """Kiem tra tom tat dich chuyen dau ky - cuoi ky va nam tai tao vuot hoa thach."""
    cfg = _tao_cau_hinh_mau(tmp_path)
    ket_qua = phan_tich_xu_huong_nam(_tao_df_nam_mau(), cau_hinh=cfg)
    tom_tat = ket_qua["tom_tat"]

    assert tom_tat["nam_dau"] == 2000
    assert tom_tat["nam_cuoi"] == 2025
    assert tom_tat["tai_tao_dau_pct"] == pytest.approx(19.0)
    assert tom_tat["tai_tao_cuoi_pct"] == pytest.approx(69.5)
    assert tom_tat["thay_doi_tai_tao_pp"] == pytest.approx(50.5)
    assert tom_tat["thay_doi_hoa_thach_pp"] == pytest.approx(-48.5)
    assert tom_tat["nam_tai_tao_vuot_hoa_thach"] == 2025

    bien_dong = ket_qua["bang_bien_dong"]
    assert pd.isna(bien_dong.iloc[0]["chenh_tai_tao_pp"])
    assert bien_dong.iloc[1]["chenh_tai_tao_pp"] == pytest.approx(50.5)


def test_phan_tich_nam_so_sanh_quoc_gia_va_luu_csv(tmp_path: Path) -> None:
    """Kiem tra xep hang quoc gia chuyen dich manh va xuat tep CSV."""
    cfg = _tao_cau_hinh_mau(tmp_path)
    bo_pt = PhanTichXuHuongNam(_tao_df_nam_mau(), cau_hinh=cfg)

    bang_nam = bo_pt.thong_ke_co_cau_theo_nam()
    bang_bien_dong = bo_pt.tim_bien_dong_chu_y(bang_nam)
    bang_qg = bo_pt.so_sanh_quoc_gia()

    # Nuoc B tang tu 10% -> 70% (+60 diem phan tram) dung dau
    assert bang_qg.iloc[0]["iso3"] == "BBB"
    assert bang_qg.iloc[0]["thay_doi_tai_tao_pp"] == pytest.approx(60.0)

    tieu_bieu = bo_pt.chon_quoc_gia_tieu_bieu(bang_qg, so_luong=2)
    assert len(tieu_bieu) == 2

    duong_dan = bo_pt.luu_ket_qua_bang(bang_nam, bang_bien_dong, bang_qg)
    assert len(duong_dan) == 3
    for tep in duong_dan.values():
        assert tep.is_file()
        assert tep.stat().st_size > 0


def test_phan_tich_nam_ca_bien_bang_rong(tmp_path: Path) -> None:
    """Ca bien: bang dau vao rong phai phat LoiDuLieuRong."""
    cfg = _tao_cau_hinh_mau(tmp_path)
    with pytest.raises(LoiDuLieuRong):
        PhanTichXuHuongNam(pd.DataFrame(), cau_hinh=cfg)


def test_phan_tich_nam_ca_bien_thieu_cot(tmp_path: Path) -> None:
    """Ca bien: bang thieu cot bat buoc phai phat LoiThieuCot."""
    cfg = _tao_cau_hinh_mau(tmp_path)
    df_thieu = _tao_df_nam_mau().drop(columns=["Renewable Share"])
    with pytest.raises(LoiThieuCot):
        PhanTichXuHuongNam(df_thieu, cau_hinh=cfg)


def test_phan_tich_nam_ca_bien_cot_toan_thieu_va_mau_bang_khong(tmp_path: Path) -> None:
    """Ca bien: mau so bang 0 hoac cot toan NaN khong gay chia cho 0 ma tra NaN."""
    cfg = _tao_cau_hinh_mau(tmp_path)
    df = _tao_df_nam_mau().iloc[:2].copy()
    df["Total Generation"] = 0.0
    df["Renewable Generation"] = [float("nan"), float("nan")]
    df["Renewable Share"] = [float("nan"), float("nan")]

    bo_pt = PhanTichXuHuongNam(df, cau_hinh=cfg)
    bang_nam = bo_pt.thong_ke_co_cau_theo_nam()
    assert pd.isna(bang_nam.iloc[0]["ty_trong_tai_tao_khu_vuc_pct"])
    assert pd.isna(bang_nam.iloc[0]["trung_vi_tai_tao_quoc_gia_pct"])


def test_phan_tich_nam_trung_khoa_phat_loi(tmp_path: Path) -> None:
    """Ca bien: ban ghi trung khoa (iso3, Year) phai phat LoiDinhDangDuLieu."""
    cfg = _tao_cau_hinh_mau(tmp_path)
    df = _tao_df_nam_mau()
    df_trung = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    with pytest.raises(LoiDinhDangDuLieu):
        PhanTichXuHuongNam(df_trung, cau_hinh=cfg)


def test_phan_tich_nam_phuong_thuc_dac_biet_va_property(tmp_path: Path) -> None:
    """Kiem tra __len__, __repr__, __eq__ va thuoc tinh cong khai."""
    cfg = _tao_cau_hinh_mau(tmp_path)
    df = _tao_df_nam_mau()
    pt1 = PhanTichXuHuongNam(df, cau_hinh=cfg)
    pt2 = PhanTichXuHuongNam(df.copy(), cau_hinh=cfg)

    assert len(pt1) == 6
    assert pt1.khoang_nam == (2000, 2025)
    assert pt1 == pt2
    assert "PhanTichXuHuongNam" in repr(pt1)
    assert len(pt1.du_lieu) == 6


def test_ve_bieu_do_nam_tao_du_3_tep_png(tmp_path: Path) -> None:
    """Kiem tra ve va luu du 3 tep PNG bieu do theo nam."""
    cfg = _tao_cau_hinh_mau(tmp_path)
    ket_qua = phan_tich_xu_huong_nam(_tao_df_nam_mau(), cau_hinh=cfg)

    ds_tep = ve_bieu_do_nam(
        bang_nam=ket_qua["bang_nam"],
        bang_tieu_bieu=ket_qua["quoc_gia_tieu_bieu"],
        cau_hinh=cfg,
    )
    assert len(ds_tep) == 3
    for tep in ds_tep:
        assert tep.is_file()
        assert tep.suffix == ".png"
        assert tep.stat().st_size > 1000


def test_ve_bieu_do_nam_ca_bien_rong_va_thieu_cot(tmp_path: Path) -> None:
    """Kiem tra ve bieu do voi bang rong va bang thieu cot."""
    cfg = _tao_cau_hinh_mau(tmp_path)
    bo_ve = VeBieuDoNam(cau_hinh=cfg)

    with pytest.raises(LoiDuLieuRong):
        bo_ve.ve_xu_huong_4_nguon_chinh(pd.DataFrame())

    with pytest.raises(LoiThieuCot):
        bo_ve.ve_tai_tao_va_hoa_thach(pd.DataFrame({"Year": [2020]}))
