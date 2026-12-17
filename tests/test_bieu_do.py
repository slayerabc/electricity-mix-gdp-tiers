"""Kiem thu don vi cho bieu_do.py va giao dien cong khai Muc 5.2 (chay offline)."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

THU_MUC_GOC = Path(__file__).resolve().parents[1]
THU_MUC_SRC = THU_MUC_GOC / "src"
for duong_dan in (THU_MUC_GOC, THU_MUC_SRC):
    if str(duong_dan) not in sys.path:
        sys.path.insert(0, str(duong_dan))

import co_cau_dien_gdp as goi_chinh  # noqa: E402
from co_cau_dien_gdp import (  # noqa: E402
    lam_sach,
    nap_du_lieu,
    thong_ke_lam_sach,
    tong_hop,
    tra_loi_cau_hoi,
    ve_bieu_do,
)
from co_cau_dien_gdp.lop_co_so import LoiDuLieuRong, LoiThieuCot  # noqa: E402


def _tao_bang_tong_hop_mau() -> pd.DataFrame:
    """Tao bang du lieu da tinh ty trong va gdp_tier de kiem thu ve bieu do."""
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
                "gdp_tier": "Q1_thap",
            },
            {
                "country": "Nuoc B",
                "iso3": "BBB",
                "Year": 2000,
                "hydro": 5.0,
                "wind": 5.0,
                "solar": 0.0,
                "nuclear": 0.0,
                "bioenergy": 0.0,
                "other_renewables": 0.0,
                "Renewable Generation": 10.0,
                "Fossil Generation": 90.0,
                "Total Generation": 100.0,
                "Renewable Share": 10.0,
                "Fossil Share": 90.0,
                "Hydro Share": 5.0,
                "Wind Share": 5.0,
                "Solar Share": 0.0,
                "gdp_tier": "Q4_cao",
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
                "gdp_tier": "Q1_thap",
            },
            {
                "country": "Nuoc B",
                "iso3": "BBB",
                "Year": 2025,
                "hydro": 10.0,
                "wind": 40.0,
                "solar": 20.0,
                "nuclear": 0.0,
                "bioenergy": 0.0,
                "other_renewables": 0.0,
                "Renewable Generation": 70.0,
                "Fossil Generation": 30.0,
                "Total Generation": 100.0,
                "Renewable Share": 70.0,
                "Fossil Share": 30.0,
                "Hydro Share": 10.0,
                "Wind Share": 40.0,
                "Solar Share": 20.0,
                "gdp_tier": "Q4_cao",
            },
        ]
    )


def test_goi_chinh_xuat_du_sau_ham_cong_khai() -> None:
    """Kiem tra __init__.py xuat dung 6 ham cong khai theo Muc 5.2."""
    ky_vong = [
        "nap_du_lieu",
        "lam_sach",
        "thong_ke_lam_sach",
        "tong_hop",
        "tra_loi_cau_hoi",
        "ve_bieu_do",
    ]
    assert goi_chinh.__all__ == ky_vong
    assert callable(nap_du_lieu)
    assert callable(lam_sach)
    assert callable(thong_ke_lam_sach)
    assert callable(tong_hop)
    assert callable(tra_loi_cau_hoi)
    assert callable(ve_bieu_do)


def test_ve_bieu_do_tao_tep_png_chi_trong_thu_muc_ra(tmp_path: Path) -> None:
    """Truong hop thuong: ve_bieu_do tao cac tep PNG hop le trong thu_muc_ra."""
    df = _tao_bang_tong_hop_mau()
    thu_muc_ra = tmp_path / "hinh_ra"
    ds_tep = ve_bieu_do(df, thu_muc_ra)

    assert len(ds_tep) >= 3
    for tep in ds_tep:
        assert tep.parent == thu_muc_ra
        assert tep.is_file()
        assert tep.suffix == ".png"
        assert tep.stat().st_size > 1000


def test_ve_bieu_do_khong_co_gdp_tier_van_ve_du_nam(tmp_path: Path) -> None:
    """Truong hop khong co cot gdp_tier van ve du bieu do xu huong theo nam."""
    df = _tao_bang_tong_hop_mau().drop(columns=["gdp_tier"])
    thu_muc_ra = tmp_path / "hinh_nam"
    ds_tep = ve_bieu_do(df, thu_muc_ra)

    assert len(ds_tep) == 3
    assert all(t.is_file() for t in ds_tep)


def test_ve_bieu_do_ca_bien_bang_rong_va_thieu_cot(tmp_path: Path) -> None:
    """Ca bien: ve_bieu_do phat LoiDuLieuRong va LoiThieuCot dung loai."""
    with pytest.raises(LoiDuLieuRong):
        ve_bieu_do(pd.DataFrame(), tmp_path)

    with pytest.raises(LoiThieuCot):
        ve_bieu_do(pd.DataFrame({"Year": [2024]}), tmp_path)


def test_chay_cli_loi_cau_hinh_va_giai_doan_khong_hop_le(tmp_path: Path) -> None:
    """Kiem tra chay.py xu ly loi thieu cau hinh va tham so sai dung ma thoat."""
    import subprocess

    kq_cau_hinh = subprocess.run(
        [
            sys.executable,
            str(THU_MUC_GOC / "chay.py"),
            "--giai-doan",
            "tat-ca",
            "--cau-hinh",
            str(tmp_path / "khong_ton_tai.yaml"),
        ],
        cwd=THU_MUC_GOC,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert kq_cau_hinh.returncode != 0
    assert "Traceback" not in kq_cau_hinh.stderr

    kq_giai_doan = subprocess.run(
        [
            sys.executable,
            str(THU_MUC_GOC / "chay.py"),
            "--giai-doan",
            "sai-giai-doan",
        ],
        cwd=THU_MUC_GOC,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert kq_giai_doan.returncode != 0