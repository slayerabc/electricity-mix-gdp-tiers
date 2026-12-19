"""Kiem thu don vi cho bieu_do.py, giao dien cong khai Muc 5.2 va CLI chay.py."""

from __future__ import annotations

import inspect
from pathlib import Path
import subprocess
import sys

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
from co_cau_dien_gdp.bieu_do import (  # noqa: E402
    VeBieuDoNam,
    ve_bieu_do_gdp,
)
from co_cau_dien_gdp.lop_co_so import (  # noqa: E402
    LoiDinhDangDuLieu,
    LoiDuLieuRong,
    LoiThieuCot,
)
from co_cau_dien_gdp.phan_tich import tai_cau_hinh  # noqa: E402

TEP_CAU_HINH = THU_MUC_GOC / "cau_hinh.yaml"


def _tao_bang_tong_hop_mau(so_quoc_gia: int = 4) -> pd.DataFrame:
    """Tao bang du lieu da tinh ty trong va gdp_tier de kiem thu ve bieu do."""
    cac_nhom = ["Q1_thap", "Q2_trung_binh_thap", "Q3_trung_binh_cao", "Q4_cao"]
    dong: list[dict[str, object]] = []
    for nam in (2000, 2025):
        for i in range(so_quoc_gia):
            tong = 100.0 + i * 25.0
            tai_tao = 20.0 + i * 4.0 + (nam - 2000) * 1.2
            hoa_thach = max(5.0, tong - tai_tao - 10.0)
            hat_nhan = max(0.0, tong - tai_tao - hoa_thach)
            hydro = tai_tao * 0.45
            wind = tai_tao * 0.35
            solar = tai_tao * 0.20
            dong.append(
                {
                    "country": f"Nuoc {i + 1}",
                    "iso3": f"C{i + 1:02d}",
                    "Year": nam,
                    "hydro": hydro,
                    "wind": wind,
                    "solar": solar,
                    "nuclear": hat_nhan,
                    "bioenergy": 0.0,
                    "other_renewables": 0.0,
                    "Renewable Generation": tai_tao,
                    "Fossil Generation": hoa_thach,
                    "Total Generation": tong,
                    "Renewable Share": tai_tao / tong * 100.0,
                    "Fossil Share": hoa_thach / tong * 100.0,
                    "Hydro Share": hydro / tong * 100.0,
                    "Wind Share": wind / tong * 100.0,
                    "Solar Share": solar / tong * 100.0,
                    "gdp_tier": cac_nhom[i % len(cac_nhom)],
                }
            )
    return pd.DataFrame(dong)


def test_goi_chinh_xuat_du_sau_ham_cong_khai() -> None:
    """Kiem tra __init__.py xuat dung 6 ham cong khai va chu ky ve_bieu_do Muc 5.2."""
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

    tham_so = list(inspect.signature(ve_bieu_do).parameters.values())
    assert [ts.name for ts in tham_so] == ["df", "thu_muc_ra"]
    assert all(ts.default is inspect.Parameter.empty for ts in tham_so)


def test_ve_bieu_do_tao_tep_png_chi_trong_thu_muc_ra(tmp_path: Path) -> None:
    """Truong hop thuong: ve_bieu_do tao 6 tep PNG nam va GDP trong thu_muc_ra."""
    df = _tao_bang_tong_hop_mau(so_quoc_gia=6)
    thu_muc_ra = tmp_path / "hinh_ra"
    ds_tep = ve_bieu_do(df, thu_muc_ra)

    assert len(ds_tep) == 6
    for tep in ds_tep:
        assert tep.parent == thu_muc_ra
        assert tep.is_file()
        assert tep.suffix == ".png"
        assert tep.stat().st_size > 1000


def test_ve_bieu_do_khong_co_gdp_tier_van_ve_du_nam(tmp_path: Path) -> None:
    """Truong hop khong co cot gdp_tier van ve du 3 bieu do xu huong theo nam."""
    df = _tao_bang_tong_hop_mau().drop(columns=["gdp_tier"])
    thu_muc_ra = tmp_path / "hinh_nam"
    ds_tep = ve_bieu_do(df, thu_muc_ra)

    assert len(ds_tep) == 3
    assert all(t.is_file() for t in ds_tep)


def test_ve_bieu_do_ca_bien_bang_rong_va_thieu_cot(tmp_path: Path) -> None:
    """Ca bien: ve_bieu_do phat LoiDuLieuRong, LoiThieuCot, LoiDinhDangDuLieu."""
    with pytest.raises(LoiDuLieuRong):
        ve_bieu_do(pd.DataFrame(), tmp_path)

    with pytest.raises(LoiThieuCot):
        ve_bieu_do(pd.DataFrame({"Year": [2024]}), tmp_path)

    with pytest.raises(LoiDinhDangDuLieu):
        ve_bieu_do({"gdp": {}}, tmp_path)  # type: ignore[arg-type]

    with pytest.raises(LoiDinhDangDuLieu):
        ve_bieu_do(_tao_bang_tong_hop_mau(), "")


def test_ve_bieu_do_gdp_bang_rong_va_year_toan_nan(tmp_path: Path) -> None:
    """Ca bien: ve_bieu_do_gdp khong nem ValueError khi bang rong hoac Year toan NaN."""
    bang_rong_co_cot = pd.DataFrame(
        columns=["Year", "gdp_tier", "trung_vi_tai_tao_pct"]
    )
    bang_chenh_lech = pd.DataFrame(
        {"Year": [2020], "chenh_lech_q4_q1_diem_pt": [10.0]}
    )
    bang_co_cau = pd.DataFrame(
        {
            "gdp_tier": ["Q1_thap", "Q4_cao"],
            "hydro_trung_vi_pct": [10.0, 20.0],
            "wind_trung_vi_pct": [5.0, 15.0],
            "solar_trung_vi_pct": [2.0, 8.0],
            "fossil_trung_vi_pct": [50.0, 30.0],
        }
    )

    with pytest.raises(LoiDuLieuRong):
        ve_bieu_do_gdp(
            bang_trung_vi=bang_rong_co_cot,
            bang_chenh_lech=bang_chenh_lech,
            bang_co_cau=bang_co_cau,
            thu_muc_ra=tmp_path,
            cau_hinh=TEP_CAU_HINH,
        )

    bang_year_nan = pd.DataFrame(
        {
            "Year": [float("nan"), float("nan")],
            "gdp_tier": ["Q1_thap", "Q4_cao"],
            "trung_vi_tai_tao_pct": [10.0, 30.0],
        }
    )
    with pytest.raises(LoiDinhDangDuLieu):
        ve_bieu_do_gdp(
            bang_trung_vi=bang_year_nan,
            bang_chenh_lech=bang_chenh_lech,
            bang_co_cau=bang_co_cau,
            thu_muc_ra=tmp_path,
            cau_hinh=TEP_CAU_HINH,
        )


def test_ve_bieu_do_nam_kiem_tra_dpi_toi_thieu(tmp_path: Path) -> None:
    """Ca bien: VeBieuDoNam tu choi dpi nho hon dpi_toi_thieu (150)."""
    cau_hinh = tai_cau_hinh(TEP_CAU_HINH)
    cau_hinh["bieu_do"] = {
        **cau_hinh.get("bieu_do", {}),
        "dpi": 72,
        "dpi_toi_thieu": 150,
    }
    with pytest.raises(LoiDinhDangDuLieu):
        VeBieuDoNam(thu_muc_ra=tmp_path, cau_hinh=cau_hinh)


def test_ve_bieu_do_loc_quoc_gia_tieu_bieu(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kiem tra ve_bieu_do loc nhom tieu bieu (<= 8 nuoc) khi ve h3."""
    so_quoc_gia_ve: list[int] = []
    ham_goc = VeBieuDoNam.ve_so_sanh_quoc_gia

    def theo_doi(
        self: VeBieuDoNam,
        bang_tieu_bieu: pd.DataFrame,
        ten_tep: str = "h3_so_sanh_quoc_gia_tieu_bieu.png",
    ) -> Path:
        so_quoc_gia_ve.append(len(bang_tieu_bieu))
        return ham_goc(self, bang_tieu_bieu, ten_tep=ten_tep)

    monkeypatch.setattr(VeBieuDoNam, "ve_so_sanh_quoc_gia", theo_doi)

    df = _tao_bang_tong_hop_mau(so_quoc_gia=15)
    ve_bieu_do(df, tmp_path)
    assert len(so_quoc_gia_ve) == 1
    assert 1 <= so_quoc_gia_ve[0] <= 8
    assert so_quoc_gia_ve[0] < 15


def test_chay_cli_loi_cau_hinh_va_giai_doan_khong_hop_le(tmp_path: Path) -> None:
    """Kiem tra chay.py xu ly loi thieu cau hinh va tham so sai dung ma thoat."""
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
