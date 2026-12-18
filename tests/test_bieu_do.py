"""Kiem thu giao dien cong khai ve_bieu_do va cac lop ve bieu do."""

from __future__ import annotations

import inspect
from pathlib import Path
import sys

import pandas as pd
import pytest

THU_MUC_GOC = Path(__file__).resolve().parents[1]
if str(THU_MUC_GOC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_GOC))

import src.co_cau_dien_gdp as goi_chinh  # noqa: E402
from src.co_cau_dien_gdp import ve_bieu_do  # noqa: E402
from src.co_cau_dien_gdp.bieu_do import (  # noqa: E402
    VeBieuDoGdp,
    VeBieuDoNam,
    ve_bieu_do_gdp,
)
from src.co_cau_dien_gdp.lop_co_so import (  # noqa: E402
    LoiDinhDangDuLieu,
    LoiDuLieuRong,
    LoiThieuCot,
)
from src.co_cau_dien_gdp.phan_tich import tai_cau_hinh  # noqa: E402

TEP_CAU_HINH = THU_MUC_GOC / "cau_hinh.yaml"


def _tao_bang_tong_hop_mau(so_quoc_gia: int = 10) -> pd.DataFrame:
    """Tao bang du lieu cap quoc gia-nam hop le de kiem thu ve bieu do."""
    cac_nhom = ["Q1_thap", "Q2_trung_binh_thap", "Q3_trung_binh_cao", "Q4_cao"]
    dong: list[dict[str, object]] = []
    for nam in (2018, 2024):
        for i in range(so_quoc_gia):
            tong = 100.0 + i * 25.0
            tai_tao = 20.0 + i * 4.0 + (nam - 2018) * 2.0
            hoa_thach = max(5.0, tong - tai_tao - 15.0)
            hat_nhan = max(0.0, tong - tai_tao - hoa_thach)
            hydro = tai_tao * 0.45
            wind = tai_tao * 0.35
            solar = tai_tao * 0.20
            dong.append(
                {
                    "country": f"Country_{i + 1}",
                    "iso3": f"C{i + 1:02d}",
                    "Year": nam,
                    "hydro": hydro,
                    "wind": wind,
                    "solar": solar,
                    "bioenergy": 0.0,
                    "other_renewables": 0.0,
                    "coal": hoa_thach * 0.5,
                    "gas": hoa_thach * 0.5,
                    "other_fossil": 0.0,
                    "nuclear": hat_nhan,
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


def test_ve_bieu_do_chuan_chu_ky_muc_5_2() -> None:
    """Kiem tra ve_bieu_do duoc xuat trong __all__ va dung chu ky Muc 5.2."""
    assert "ve_bieu_do" in goi_chinh.__all__
    tham_so = list(inspect.signature(ve_bieu_do).parameters.values())
    assert [ts.name for ts in tham_so] == ["df", "thu_muc_ra"]
    assert all(ts.default is inspect.Parameter.empty for ts in tham_so)


def test_ve_bieu_do_hop_le_tao_png_trong_thu_muc_ra(tmp_path: Path) -> None:
    """Kiem tra ve_bieu_do xuat du 6 tep PNG nam va GDP dung thu_muc_ra."""
    df = _tao_bang_tong_hop_mau(so_quoc_gia=10)
    ds_hinh = ve_bieu_do(df, tmp_path)

    assert len(ds_hinh) == 6
    for duong_dan in ds_hinh:
        assert duong_dan.parent == tmp_path
        assert duong_dan.suffix == ".png"
        assert duong_dan.is_file()
        assert duong_dan.stat().st_size > 0


def test_ve_bieu_do_khong_co_gdp_tier_chi_ve_theo_nam(tmp_path: Path) -> None:
    """Kiem tra ve_bieu_do van xuat 3 bieu do nam khi df khong co gdp_tier."""
    df = _tao_bang_tong_hop_mau(so_quoc_gia=6).drop(columns=["gdp_tier"])
    ds_hinh = ve_bieu_do(df, tmp_path)

    assert len(ds_hinh) == 3
    assert {p.name for p in ds_hinh} == {
        "h1_xu_huong_4_nguon_chinh.png",
        "h2_tai_tao_va_hoa_thach.png",
        "h3_so_sanh_quoc_gia_tieu_bieu.png",
    }


def test_ve_bieu_do_ca_bien_bang_rong_va_thieu_cot(tmp_path: Path) -> None:
    """Kiem tra cac ca bien bang rong, thieu cot va sai kieu cua ve_bieu_do."""
    with pytest.raises(LoiDuLieuRong):
        ve_bieu_do(pd.DataFrame(), tmp_path)

    df_thieu_cot = _tao_bang_tong_hop_mau().drop(columns=["Renewable Share"])
    with pytest.raises(LoiThieuCot):
        ve_bieu_do(df_thieu_cot, tmp_path)

    with pytest.raises(LoiDinhDangDuLieu):
        ve_bieu_do({"gdp": {}}, tmp_path)  # type: ignore[arg-type]

    with pytest.raises(LoiDinhDangDuLieu):
        ve_bieu_do(_tao_bang_tong_hop_mau(), "")


def test_ve_bieu_do_gdp_bang_rong_va_year_toan_nan(tmp_path: Path) -> None:
    """Kiem tra ve_bieu_do_gdp khong nem ValueError khi bang rong hoac Year toan NaN."""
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
    """Kiem tra VeBieuDoNam tu choi dpi nho hon dpi_toi_thieu (150)."""
    cau_hinh = tai_cau_hinh(TEP_CAU_HINH)
    cau_hinh["bieu_do"] = {**cau_hinh.get("bieu_do", {}), "dpi": 72, "dpi_toi_thieu": 150}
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
