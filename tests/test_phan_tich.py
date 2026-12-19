"""Kiem thu cho src/co_cau_dien_gdp/phan_tich.py (lop TongHopDienGdp).

Chay tu thu muc goc du an:
    pytest tests/test_phan_tich.py -v
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml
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
    """Doc ban sao cau hinh chuan tu cau_hinh.yaml."""
    return copy.deepcopy(QuanLyCauHinh(TEP_CAU_HINH).du_lieu)


def tao_pt(
    df_monthly: pd.DataFrame | None = None,
    df_yearly: pd.DataFrame | None = None,
    df_world_bank: pd.DataFrame | None = None,
    config: QuanLyCauHinh | dict[str, Any] | str | Path | None = None,
) -> TongHopDienGdp:
    """Tao nhanh doi tuong TongHopDienGdp voi cau_hinh.yaml mac dinh."""
    cfg = _doc_cau_hinh_goc() if config is None else config
    return TongHopDienGdp(df_monthly, df_yearly, df_world_bank, config=cfg)


def tao_df_thang(
    iso: str = "VNM",
    ten: str = "Vietnam",
    nam: int = 2020,
    thang: Any = range(1, 13),
    **nguon: Any,
) -> pd.DataFrame:
    """Tao du lieu thang dang rong de kiem thu."""
    danh_sach_thang = list(thang)
    du_lieu: dict[str, Any] = {
        "Country": ten,
        "ISO 3 code": iso,
        "Date": [f"{nam}-{m:02d}-01" for m in danh_sach_thang],
    }
    for ten_cot, gia_tri in nguon.items():
        du_lieu[ten_cot.replace("_", " ")] = gia_tri
    return pd.DataFrame(du_lieu)


def tao_df_dai(thang: Any = range(1, 13)) -> pd.DataFrame:
    """Tao du lieu thang dang dai (giong dau ra Ember): moi dong la mot nguon."""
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
        columns=[
            "country",
            "iso3",
            "date",
            "source",
            "is_aggregated_source",
            "generation_twh",
        ],
    )


def tao_df_nam(**cot: list[Any]) -> pd.DataFrame:
    """Tao bang nam dang rong: moi dong la mot quoc gia."""
    n = len(next(iter(cot.values())))
    du_lieu: dict[str, Any] = {
        "ISO 3 code": [f"C{i}" for i in range(n)],
        "Year": [2020] * n,
    }
    du_lieu.update({k.replace("_", " "): v for k, v in cot.items()})
    return pd.DataFrame(du_lieu)


def lay(
    df: pd.DataFrame,
    cot_iso: str,
    iso: str,
    cot: str,
    **dieu_kien: Any,
) -> Any:
    """Lay mot gia tri don le tu df theo ISO3 va cac dieu kien phu."""
    mask = df[cot_iso] == iso
    for k, v in dieu_kien.items():
        mask &= df[k] == v
    ket_qua = df.loc[mask, cot]
    assert len(ket_qua) == 1, f"Mong doi dung 1 dong, nhan {len(ket_qua)}"
    return ket_qua.iloc[0]


# ===========================================================================
# Ham tien ich va cau hinh
# ===========================================================================
class TestTienIch:
    """Kiem thu cac ham tien ich, doc cau hinh YAML va dunder cua TongHopDienGdp."""

    def test_tinh_tong_bo_qua_nan_nhung_giu_nan_neu_thieu_het(self) -> None:
        """Cong bo qua NaN cuc bo, nhung giu NaN khi toan bo cot deu thieu."""
        df = pd.DataFrame({"a": [1.0, np.nan, np.nan], "b": [2.0, 3.0, np.nan]})
        ket_qua = tinh_tong(df, ["a", "b"])
        assert ket_qua.iloc[0] == 3.0
        assert ket_qua.iloc[1] == 3.0
        assert np.isnan(ket_qua.iloc[2])

    def test_chia_phan_tram_xu_ly_mau_so_khong_va_thieu(self) -> None:
        """Mau so <= 0 hoac tu so thieu phai tra ve NaN."""
        tu = pd.Series([1.0, 1.0, np.nan, 0.0, 1.0])
        mau = pd.Series([4.0, 0.0, 4.0, 4.0, -2.0])
        ket_qua = chia_phan_tram(tu, mau)
        assert ket_qua.iloc[0] == 25.0
        assert np.isnan(ket_qua.iloc[1])
        assert np.isnan(ket_qua.iloc[2])
        assert ket_qua.iloc[3] == 0.0
        assert np.isnan(ket_qua.iloc[4])

    def test_tai_cau_hinh_khong_co_tep_phat_cau_hinh_error(
        self, tmp_path: Path
    ) -> None:
        """Doc tep YAML khong ton tai phai phat ngoai le CauHinhError."""
        with pytest.raises(CauHinhError):
            tai_cau_hinh(tmp_path / "khong_ton_tai.yaml")

    def test_tai_cau_hinh_doc_tep_yaml_va_khoi_tao_tu_duong_dan(
        self, tmp_path: Path
    ) -> None:
        """Khoi tao TongHopDienGdp tu duong dan YAML va QuanLyCauHinh."""
        cfg = _doc_cau_hinh_goc()
        tep = tmp_path / "cfg.yaml"
        tep.write_text(
            yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        pt_1 = TongHopDienGdp(None, None, None, config=tep)
        pt_2 = TongHopDienGdp(None, None, None, config=QuanLyCauHinh(tep))
        assert pt_1 == pt_2
        assert "TongHopDienGdp" in repr(pt_1)
        assert pt_1.quy_uoc_mua[12] == cfg["phan_tich"]["mua"]["12"]
        assert pt_1.chuan_hoa_nguon["onshore wind"] == "wind"
        assert pt_1.chi_so_gdp == cfg["world_bank_api"]["chi_so"]

    def test_khoi_tao_voi_config_thieu_muc_phat_loi_dinh_dang(self) -> None:
        """Config rong hoac thieu khoa bat buoc phai phat LoiDinhDangDuLieu."""
        with pytest.raises(LoiDinhDangDuLieu):
            TongHopDienGdp(None, None, None, config={})

        cfg_thieu = _doc_cau_hinh_goc()
        del cfg_thieu["phan_tich"]["nguon_hat_nhan"]
        with pytest.raises(LoiDinhDangDuLieu, match="nguon_hat_nhan"):
            TongHopDienGdp(None, None, None, config=cfg_thieu)


# ===========================================================================
# Ham 1: tong_hop_theo_nam
# ===========================================================================
class TestTongHopTheoNam:
    """Kiem thu phuong thuc tong_hop_theo_nam."""

    def test_du_lieu_binh_thuong(self) -> None:
        """Cong dung san luong thang thanh san luong nam cho nhieu quoc gia."""
        vn = tao_df_thang("VNM", "Vietnam", 2020, Hydro=1.0, Wind=2.0, Coal=3.0)
        vn_2021 = tao_df_thang(
            "VNM", "Vietnam", 2021, thang=range(1, 7), Hydro=1.0, Wind=0.0, Coal=1.0
        )
        lao = tao_df_thang("LAO", "Laos", 2020, Hydro=0.5, Wind=0.0, Coal=0.0)
        df = pd.concat([vn, vn_2021, lao], ignore_index=True)

        kq = tao_pt(df).tong_hop_theo_nam()

        assert len(kq) == 3
        assert lay(kq, "ISO 3 code", "VNM", "Hydro", Year=2020) == pytest.approx(12.0)
        assert lay(kq, "ISO 3 code", "VNM", "Wind", Year=2020) == pytest.approx(24.0)
        assert lay(kq, "ISO 3 code", "VNM", "Coal", Year=2020) == pytest.approx(36.0)
        assert lay(kq, "ISO 3 code", "VNM", "Hydro", Year=2021) == pytest.approx(6.0)
        assert lay(kq, "ISO 3 code", "LAO", "Hydro", Year=2020) == pytest.approx(6.0)

    def test_giu_dung_thong_tin_quoc_gia_va_nam(self) -> None:
        """Giu dung ten quoc gia, ma ISO3 va nam sau khi tong hop."""
        df = tao_df_thang("VNM", "Vietnam", 2020, Hydro=1.0)
        kq = tao_pt(df).tong_hop_theo_nam()
        assert kq.loc[0, "Country"] == "Vietnam"
        assert kq.loc[0, "ISO 3 code"] == "VNM"
        assert kq.loc[0, "Year"] == 2020

    def test_khong_tao_cot_phu_va_khong_cong_nham_nam_thang(self) -> None:
        """Chi giu dung cac cot khoa va cot san luong nguon dien."""
        df = tao_df_thang("VNM", "Vietnam", 2020, Hydro=1.0, Wind=2.0)
        kq = tao_pt(df).tong_hop_theo_nam()
        assert set(kq.columns) == {"Country", "ISO 3 code", "Year", "Hydro", "Wind"}

    def test_khong_lam_thay_doi_dataframe_dau_vao(self) -> None:
        """Tong hop theo nam khong duoc sua doi DataFrame truyen vao."""
        df = tao_df_thang("VNM", "Vietnam", 2020, Hydro=1.0, Wind=2.0)
        ban_sao = df.copy(deep=True)
        tao_pt(df).tong_hop_theo_nam()
        assert_frame_equal(df, ban_sao)

    def test_chuan_hoa_khoang_trang_va_chu_hoa_iso3(self) -> None:
        """Cat khoang trang ten quoc gia va viet hoa ma ISO3."""
        df = tao_df_thang(" vnm ", "  Vietnam ", 2020, Hydro=1.0)
        kq = tao_pt(df).tong_hop_theo_nam()
        assert kq.loc[0, "ISO 3 code"] == "VNM"
        assert kq.loc[0, "Country"] == "Vietnam"

    def test_dang_dai_giu_hard_coal_va_bo_dong_tong_hop_net_imports(self) -> None:
        """Gop Onshore/Offshore -> wind, giu Hard coal, bo Fossil va Net imports."""
        kq = tao_pt(tao_df_dai()).tong_hop_theo_nam()
        assert len(kq) == 1
        assert kq.loc[0, "iso3"] == "VNM"
        assert kq.loc[0, "hydro"] == pytest.approx(12.0)
        assert kq.loc[0, "wind"] == pytest.approx(12.0)
        assert kq.loc[0, "coal"] == pytest.approx(24.0)
        assert "fossil" not in kq.columns
        assert "net_imports" not in kq.columns

    def test_thieu_mot_vai_thang_van_cong_cac_thang_con_lai(self) -> None:
        """Thieu 2 thang van cong dung 10 thang con lai."""
        hydro = [1.0] * 12
        hydro[0] = hydro[1] = np.nan
        kq = tao_pt(tao_df_thang(Hydro=hydro)).tong_hop_theo_nam()
        assert kq.loc[0, "Hydro"] == pytest.approx(10.0)

    def test_thieu_ca_nam_ra_nan_khong_phai_khong(self) -> None:
        """Nguon thieu toan bo 12 thang phai ra NaN, khong phai 0."""
        df = tao_df_thang(Hydro=1.0, Wind=np.nan)
        kq = tao_pt(df).tong_hop_theo_nam()
        assert kq.loc[0, "Hydro"] == pytest.approx(12.0)
        assert np.isnan(kq.loc[0, "Wind"])

    def test_gia_tri_chu_duoc_coi_la_thieu(self) -> None:
        """Gia tri chu trong generation_twh duoc ep thanh NaN khi tong hop."""
        df = tao_df_dai()
        df["generation_twh"] = df["generation_twh"].astype(object)
        mask = (df["source"] == "Hydro") & (df["date"] == "2020-01-01")
        df.loc[mask, "generation_twh"] = "abc"
        kq = tao_pt(df).tong_hop_theo_nam()
        assert kq.loc[0, "hydro"] == pytest.approx(11.0)

    def test_ngay_khong_hop_le(self) -> None:
        """Cot Date chua gia tri sai dinh dang phat LoiDinhDangDuLieu."""
        df = tao_df_thang(thang=[1, 2], Hydro=1.0)
        df.loc[1, "Date"] = "khong-phai-ngay"
        with pytest.raises(LoiDinhDangDuLieu, match="ngay thang khong hop le"):
            tao_pt(df).tong_hop_theo_nam()

    def test_trung_khoa_quoc_gia_nam_thang(self) -> None:
        """Trung khoa (ISO3, Year, Month) phat LoiDinhDangDuLieu."""
        df = tao_df_thang(thang=[1, 1], Hydro=1.0)
        with pytest.raises(LoiDinhDangDuLieu, match="trung khoa"):
            tao_pt(df).tong_hop_theo_nam()

    def test_thieu_cot_ngay(self) -> None:
        """Thieu cot Date phat LoiThieuCot."""
        df = tao_df_thang(Hydro=1.0).drop(columns=["Date"])
        with pytest.raises(LoiThieuCot, match="ngay"):
            tao_pt(df).tong_hop_theo_nam()

    def test_thieu_cot_iso3(self) -> None:
        """Thieu cot ISO 3 code phat LoiThieuCot."""
        df = tao_df_thang(Hydro=1.0).drop(columns=["ISO 3 code"])
        with pytest.raises(LoiThieuCot, match="ISO3"):
            tao_pt(df).tong_hop_theo_nam()

    def test_khong_co_cot_san_luong(self) -> None:
        """Khong co cot san luong so hop le phat LoiThieuCot."""
        df = tao_df_thang().loc[:, ["Country", "ISO 3 code", "Date"]]
        with pytest.raises(LoiThieuCot, match="san luong"):
            tao_pt(df).tong_hop_theo_nam()

    @pytest.mark.parametrize("df_rong", [None, pd.DataFrame()])
    def test_dataframe_rong(self, df_rong: pd.DataFrame | None) -> None:
        """DataFrame rong hoac None phat LoiDuLieuRong."""
        with pytest.raises(LoiDuLieuRong, match="rong"):
            tao_pt(df_rong).tong_hop_theo_nam()

    def test_truyen_df_truc_tiep_thay_vi_dung_df_luc_khoi_tao(self) -> None:
        """Ho tro truyen df_monthly truc tiep vao tong_hop_theo_nam."""
        pt = tao_pt(df_monthly=None)
        kq = pt.tong_hop_theo_nam(tao_df_thang(Hydro=1.0))
        assert kq.loc[0, "Hydro"] == pytest.approx(12.0)


# ===========================================================================
# Ham 2: tong_hop_theo_mua
# ===========================================================================
class TestTongHopTheoMua:
    """Kiem thu phuong thuc tong_hop_theo_mua."""

    @pytest.mark.parametrize("thang", [1, 2, 3, 5, 6, 8, 9, 11, 12])
    def test_phan_loai_thang_vao_dung_mua(self, thang: int) -> None:
        """Moi thang duoc gan dung ten mua theo phan_tich.mua trong cau_hinh.yaml."""
        cfg = _doc_cau_hinh_goc()
        mua_ky_vong = cfg["phan_tich"]["mua"][str(thang)]
        df = tao_df_thang(thang=[thang], Hydro=1.0)
        kq = tao_pt(df, config=cfg).tong_hop_theo_mua()
        assert kq.loc[0, "Season"] == mua_ky_vong

    def test_tong_hop_dung_san_luong_moi_mua(self) -> None:
        """Cong dung san luong theo tung mua trong nam du 12 thang."""
        df = tao_df_thang(Hydro=[float(m) for m in range(1, 13)])
        kq = tao_pt(df).tong_hop_theo_mua()

        assert len(kq) == 4
        assert lay(kq, "ISO 3 code", "VNM", "Hydro", Season="Winter") == pytest.approx(
            1 + 2 + 12
        )
        assert lay(kq, "ISO 3 code", "VNM", "Hydro", Season="Spring") == pytest.approx(
            3 + 4 + 5
        )
        assert lay(kq, "ISO 3 code", "VNM", "Hydro", Season="Summer") == pytest.approx(
            6 + 7 + 8
        )
        assert lay(kq, "ISO 3 code", "VNM", "Hydro", Season="Autumn") == pytest.approx(
            9 + 10 + 11
        )

    def test_du_12_thang_moi_mua_deu_day_du(self) -> None:
        """Du 12 thang thi ca 4 mua deu co mua_day_du=True va 3/3 thang."""
        kq = tao_pt(tao_df_thang(Hydro=1.0)).tong_hop_theo_mua()
        assert kq["mua_day_du"].all()
        assert (kq["so_thang_co_du_lieu"] == 3).all()
        assert (kq["so_thang_ky_vong"] == 3).all()

    def test_thieu_thang_danh_dau_mua_chua_day_du(self) -> None:
        """Thieu thang 2 thi mua Winter duoc danh dau mua_day_du=False."""
        df = tao_df_thang(thang=[m for m in range(1, 13) if m != 2], Hydro=1.0)
        kq = tao_pt(df).tong_hop_theo_mua()

        winter = kq[kq["Season"] == "Winter"].iloc[0]
        assert winter["so_thang_co_du_lieu"] == 2
        assert not winter["mua_day_du"]
        assert winter["Hydro"] == pytest.approx(2.0)

        cac_mua_khac = kq[kq["Season"] != "Winter"]
        assert cac_mua_khac["mua_day_du"].all()

    def test_chi_co_thang_dau_nam_va_cuoi_nam(self) -> None:
        """Thang 12 thuoc Winter cua chinh nam duong lich do."""
        df = pd.concat(
            [
                tao_df_thang(nam=2020, thang=[12], Hydro=5.0),
                tao_df_thang(nam=2021, thang=[1], Hydro=7.0),
            ],
            ignore_index=True,
        )
        kq = tao_pt(df).tong_hop_theo_mua()

        assert len(kq) == 2
        assert lay(
            kq, "ISO 3 code", "VNM", "Hydro", Year=2020, Season="Winter"
        ) == pytest.approx(5.0)
        assert lay(
            kq, "ISO 3 code", "VNM", "Hydro", Year=2021, Season="Winter"
        ) == pytest.approx(7.0)
        assert not kq["mua_day_du"].any()

    def test_khong_trung_khoa_iso3_nam_mua(self) -> None:
        """Ket qua theo mua khong bi trung khoa (ISO3, Year, Season)."""
        df = pd.concat(
            [
                tao_df_thang("VNM", nam=2020, Hydro=1.0),
                tao_df_thang("LAO", "Laos", nam=2021, Hydro=1.0),
            ],
            ignore_index=True,
        )
        kq = tao_pt(df).tong_hop_theo_mua()
        assert not kq.duplicated(subset=["ISO 3 code", "Year", "Season"]).any()
        assert len(kq) == 8

    def test_thieu_gia_tri_nhung_thang_van_duoc_dem(self) -> None:
        """Thang co dong nhung gia tri NaN van duoc tinh vao so_thang_co_du_lieu."""
        hydro = [np.nan] + [1.0] * 11
        kq = tao_pt(tao_df_thang(Hydro=hydro)).tong_hop_theo_mua()
        winter = kq[kq["Season"] == "Winter"].iloc[0]
        assert winter["Hydro"] == pytest.approx(2.0)
        assert winter["so_thang_co_du_lieu"] == 3

    def test_khong_lam_thay_doi_dataframe_dau_vao(self) -> None:
        """Tong hop theo mua khong duoc sua doi DataFrame truyen vao."""
        df = tao_df_thang(Hydro=1.0)
        ban_sao = df.copy(deep=True)
        tao_pt(df).tong_hop_theo_mua()
        assert_frame_equal(df, ban_sao)

    def test_thang_chua_duoc_dinh_nghia_trong_cau_hinh(self) -> None:
        """Thang khong co trong phan_tich.mua phat LoiDinhDangDuLieu."""
        cfg = _doc_cau_hinh_goc()
        cfg["phan_tich"]["mua"] = {"1": "Winter", "2": "Winter"}
        with pytest.raises(LoiDinhDangDuLieu, match="chua duoc dinh nghia"):
            tao_pt(tao_df_thang(Hydro=1.0), config=cfg).tong_hop_theo_mua()

    def test_cau_hinh_mua_rong(self) -> None:
        """Quy uoc mua bi rong phat LoiDinhDangDuLieu."""
        pt = tao_pt(tao_df_thang(Hydro=1.0))
        pt.quy_uoc_mua = {}
        with pytest.raises(LoiDinhDangDuLieu, match="chua duoc cau hinh"):
            pt.tong_hop_theo_mua()

    def test_trung_khoa_thang(self) -> None:
        """Trung khoa thang dau vao phat LoiDinhDangDuLieu."""
        df = tao_df_thang(thang=[1, 1], Hydro=1.0)
        with pytest.raises(LoiDinhDangDuLieu, match="trung khoa"):
            tao_pt(df).tong_hop_theo_mua()


# ===========================================================================
# Ham 3: tinh_ty_trong
# ===========================================================================
class TestTinhTyTrong:
    """Kiem thu phuong thuc tinh_ty_trong."""

    def test_tinh_dung_san_luong_va_ty_trong(self) -> None:
        """Tinh dung san luong va ty trong (%) cua cac nhom va nguon chinh."""
        df = tao_df_nam(
            hydro=[20.0], wind=[10.0], solar=[10.0], coal=[50.0], gas=[10.0]
        )
        kq = tao_pt().tinh_ty_trong(df)

        assert kq.loc[0, "Renewable Generation"] == pytest.approx(40.0)
        assert kq.loc[0, "Fossil Generation"] == pytest.approx(60.0)
        assert kq.loc[0, "Total Generation"] == pytest.approx(100.0)
        assert kq.loc[0, "Renewable Share"] == pytest.approx(40.0)
        assert kq.loc[0, "Fossil Share"] == pytest.approx(60.0)
        assert kq.loc[0, "Hydro Share"] == pytest.approx(20.0)
        assert kq.loc[0, "Wind Share"] == pytest.approx(10.0)
        assert kq.loc[0, "Solar Share"] == pytest.approx(10.0)

    @pytest.mark.parametrize(
        "cot, ten_chia_se",
        [("hydro", "Hydro Share"), ("wind", "Wind Share"), ("solar", "Solar Share")],
    )
    def test_ty_trong_tung_nguon_chinh(self, cot: str, ten_chia_se: str) -> None:
        """Kiem tra ty trong cua tung nguon chinh (Hydro, Wind, Solar)."""
        du_lieu = {"hydro": [0.0], "wind": [0.0], "solar": [0.0], "coal": [60.0]}
        du_lieu[cot] = [40.0]
        kq = tao_pt().tinh_ty_trong(tao_df_nam(**du_lieu))
        assert kq.loc[0, ten_chia_se] == pytest.approx(40.0)

    @pytest.mark.parametrize(
        "cot", ["hydro", "wind", "solar", "bioenergy", "other_renewables"]
    )
    def test_moi_nguon_tai_tao_duoc_tinh_vao_nhom_tai_tao(self, cot: str) -> None:
        """Moi nguon trong phan_tich.nguon_tai_tao deu cong vao Renewable."""
        kq = tao_pt().tinh_ty_trong(tao_df_nam(**{cot: [30.0], "coal": [70.0]}))
        assert kq.loc[0, "Renewable Generation"] == pytest.approx(30.0)
        assert kq.loc[0, "Fossil Generation"] == pytest.approx(70.0)

    @pytest.mark.parametrize("cot", ["coal", "gas", "other_fossil"])
    def test_moi_nguon_hoa_thach_duoc_tinh_vao_nhom_hoa_thach(self, cot: str) -> None:
        """Moi nguon trong phan_tich.nguon_hoa_thach deu cong vao Fossil."""
        kq = tao_pt().tinh_ty_trong(tao_df_nam(**{cot: [70.0], "hydro": [30.0]}))
        assert kq.loc[0, "Fossil Generation"] == pytest.approx(70.0)
        assert kq.loc[0, "Fossil Share"] == pytest.approx(70.0)

    def test_nuclear_tinh_vao_tong_noi_dia_va_bo_nguon_ngoai_danh_muc(self) -> None:
        """Hat nhan (nguon_hat_nhan) vao mau so Total; net_imports va cot la bi bo."""
        df = tao_df_nam(
            hydro=[10.0], coal=[10.0], nuclear=[80.0], net_imports=[50.0], foo=[99.0]
        )
        kq = tao_pt().tinh_ty_trong(df)
        assert kq.loc[0, "Total Generation"] == pytest.approx(100.0)
        assert kq.loc[0, "Renewable Share"] == pytest.approx(10.0)
        assert kq.loc[0, "Fossil Share"] == pytest.approx(10.0)

    def test_ten_cot_goc_duoc_chuan_hoa_theo_cau_hinh(self) -> None:
        """Onshore wind va Offshore wind duoc chuan hoa gop thanh Wind Share."""
        df = tao_df_nam(Onshore_wind=[5.0], Offshore_wind=[5.0], hydro=[90.0])
        kq = tao_pt().tinh_ty_trong(df)
        assert kq.loc[0, "Wind Share"] == pytest.approx(10.0)
        assert kq.loc[0, "Renewable Share"] == pytest.approx(100.0)

    def test_chap_nhan_hau_to_generation(self) -> None:
        """Nhan dien cot co hau to ' Generation'."""
        df = tao_df_nam(**{"Hydro_Generation": [30.0], "Coal_Generation": [70.0]})
        kq = tao_pt().tinh_ty_trong(df)
        assert kq.loc[0, "Renewable Share"] == pytest.approx(30.0)

    def test_khong_cong_trung_cot_tong_hop_co_san(self) -> None:
        """Bo qua cac cot tong hop co san, chi cong tu thanh phan noi dia."""
        df = tao_df_nam(hydro=[20.0], wind=[10.0], coal=[70.0])
        df["Renewable Generation"] = 999.0
        df["Renewables Generation"] = 999.0
        df["Fossil Generation"] = 999.0
        df["Total Generation"] = 999.0
        kq = tao_pt().tinh_ty_trong(df)
        assert kq.loc[0, "Total Generation"] == pytest.approx(100.0)
        assert kq.loc[0, "Renewable Generation"] == pytest.approx(30.0)
        assert kq.loc[0, "Fossil Generation"] == pytest.approx(70.0)

    def test_cac_ty_trong_dung_chung_mau_so_va_cong_lai_bang_100(self) -> None:
        """Khi khong co hat nhan, Renewable Share + Fossil Share = 100%."""
        df = tao_df_nam(
            hydro=[10.0, 1.0],
            wind=[5.0, 2.0],
            solar=[5.0, 3.0],
            coal=[40.0, 4.0],
            gas=[40.0, 0.0],
        )
        kq = tao_pt().tinh_ty_trong(df)
        assert (kq["Renewable Share"] + kq["Fossil Share"]).tolist() == pytest.approx(
            [100.0, 100.0]
        )
        tong_ba_nguon = kq["Hydro Share"] + kq["Wind Share"] + kq["Solar Share"]
        assert tong_ba_nguon.tolist() == pytest.approx(kq["Renewable Share"].tolist())

    def test_ty_trong_nam_trong_khoang_0_den_100(self) -> None:
        """Moi gia tri ty trong hop le deu nam trong [0, 100]."""
        df = tao_df_nam(
            hydro=[0.0, 50.0, 100.0],
            wind=[0.0, 25.0, 0.0],
            solar=[0.0, 0.0, 0.0],
            coal=[10.0, 25.0, 0.0],
        )
        kq = tao_pt().tinh_ty_trong(df)
        cot_share = [c for c in kq.columns if c.endswith("Share")]
        assert cot_share
        for c in cot_share:
            gia_tri = kq[c].dropna()
            assert ((gia_tri >= 0) & (gia_tri <= 100)).all(), c

    def test_tong_bang_khong_cho_ty_trong_nan(self) -> None:
        """Mau so bang 0 cho ty trong NaN, khong sinh vo cuc inf."""
        df = tao_df_nam(hydro=[0.0], wind=[0.0], coal=[0.0])
        kq = tao_pt().tinh_ty_trong(df)
        assert kq.loc[0, "Total Generation"] == 0.0
        for c in ["Renewable Share", "Fossil Share", "Hydro Share", "Wind Share"]:
            assert np.isnan(kq.loc[0, c]), c
        assert not np.isinf(kq.select_dtypes("number").to_numpy()).any()

    def test_thieu_toan_bo_du_lieu_cho_nan(self) -> None:
        """Toan bo nguon thieu cho Total Generation va Share la NaN."""
        df = tao_df_nam(hydro=[np.nan], wind=[np.nan], coal=[np.nan])
        kq = tao_pt().tinh_ty_trong(df)
        assert np.isnan(kq.loc[0, "Total Generation"])
        assert np.isnan(kq.loc[0, "Renewable Share"])

    def test_thieu_mot_phan_van_tinh_tren_nguon_con_lai(self) -> None:
        """Thieu hydro van tinh dung tong tren wind + coal va giu Hydro Share NaN."""
        df = tao_df_nam(hydro=[np.nan], wind=[10.0], coal=[30.0])
        kq = tao_pt().tinh_ty_trong(df)
        assert kq.loc[0, "Total Generation"] == pytest.approx(40.0)
        assert kq.loc[0, "Renewable Share"] == pytest.approx(25.0)
        assert np.isnan(kq.loc[0, "Hydro Share"])

    def test_chi_co_nhom_tai_tao_thi_hoa_thach_la_nan(self) -> None:
        """Bang khong co cot hoa thach thi Fossil Generation va Fossil Share la NaN."""
        kq = tao_pt().tinh_ty_trong(tao_df_nam(hydro=[10.0], wind=[10.0]))
        assert kq.loc[0, "Renewable Share"] == pytest.approx(100.0)
        assert np.isnan(kq.loc[0, "Fossil Generation"])
        assert np.isnan(kq.loc[0, "Fossil Share"])

    def test_gia_tri_dang_chu_duoc_ep_thanh_nan(self) -> None:
        """Gia tri chu trong cot san luong duoc ep thanh NaN an toan."""
        df = tao_df_nam(hydro=["abc"], wind=[10.0], coal=[10.0])
        kq = tao_pt().tinh_ty_trong(df)
        assert kq.loc[0, "Total Generation"] == pytest.approx(20.0)

    def test_giu_cac_cot_goc_va_khong_sua_dau_vao(self) -> None:
        """Giu nguyen cot goc va khong sua DataFrame dau vao."""
        df = tao_df_nam(hydro=[20.0], coal=[80.0])
        ban_sao = df.copy(deep=True)
        kq = tao_pt().tinh_ty_trong(df)
        assert_frame_equal(df, ban_sao)
        assert_frame_equal(kq[df.columns], df)

    def test_dung_df_yearly_khi_khong_truyen_tham_so(self) -> None:
        """Dung self.df_yearly khi goi tinh_ty_trong() khong truyen tham so."""
        df = tao_df_nam(hydro=[20.0], coal=[80.0])
        kq = tao_pt(df_yearly=df).tinh_ty_trong()
        assert kq.loc[0, "Renewable Share"] == pytest.approx(20.0)

    def test_thieu_cot_san_luong_thanh_phan(self) -> None:
        """Khong co cot san luong thuoc nhom tai tao/hoa thach phat LoiThieuCot."""
        df = pd.DataFrame({"ISO 3 code": ["VNM"], "Year": [2020], "foo": [1.0]})
        with pytest.raises(LoiThieuCot, match="san luong"):
            tao_pt().tinh_ty_trong(df)

    @pytest.mark.parametrize("df_rong", [None, pd.DataFrame()])
    def test_dataframe_rong(self, df_rong: pd.DataFrame | None) -> None:
        """DataFrame rong hoac None phat LoiDuLieuRong."""
        with pytest.raises(LoiDuLieuRong, match="rong"):
            tao_pt().tinh_ty_trong(df_rong)


# ===========================================================================
# Ham 4: hop_nhat_gdp
# ===========================================================================
@pytest.fixture
def ember() -> pd.DataFrame:
    """Bang Ember mau da tinh tong san luong va ty trong."""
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
    """Bang World Bank mau dung chi so GDP PPP."""
    return pd.DataFrame(
        {
            "countryiso3code": ["VNM", "VNM", "LAO", "THA"],
            "date": ["2019", "2020", "2020", "2020"],
            "NY.GDP.PCAP.PP.KD": [10.0, 11.0, 5.0, 99.0],
        }
    )


class TestHopNhatGdp:
    """Kiem thu phuong thuc hop_nhat_gdp."""

    def test_ghep_dung_gdp_theo_quoc_gia_va_nam(
        self, ember: pd.DataFrame, world_bank: pd.DataFrame
    ) -> None:
        """Ghep dung GDP theo cap (ISO3, Year)."""
        kq = tao_pt().hop_nhat_gdp(ember, world_bank)
        assert lay(kq, "ISO 3 code", "VNM", "NY.GDP.PCAP.PP.KD", Year=2019) == 10.0
        assert lay(kq, "ISO 3 code", "VNM", "NY.GDP.PCAP.PP.KD", Year=2020) == 11.0
        assert lay(kq, "ISO 3 code", "LAO", "NY.GDP.PCAP.PP.KD", Year=2020) == 5.0

    def test_giu_nguyen_so_dong_va_cac_cot_ember(
        self, ember: pd.DataFrame, world_bank: pd.DataFrame
    ) -> None:
        """Left join phai giu nguyen so dong va du lieu goc cua Ember."""
        kq = tao_pt().hop_nhat_gdp(ember, world_bank)
        assert len(kq) == len(ember)
        assert_frame_equal(kq[ember.columns], ember)

    def test_khong_de_lai_cot_khoa_phu(
        self, ember: pd.DataFrame, world_bank: pd.DataFrame
    ) -> None:
        """Khong de sot cot tam _iso3, _nam trong bang dau ra."""
        kq = tao_pt().hop_nhat_gdp(ember, world_bank)
        assert set(kq.columns) == set(ember.columns) | {"NY.GDP.PCAP.PP.KD"}

    def test_giu_cot_gdp_tier_tu_dau_ra_lam_sach_world_bank(
        self, ember: pd.DataFrame, world_bank: pd.DataFrame
    ) -> None:
        """Neu bang World Bank co gdp_tier (tu BoLamSachWorldBank), phai giu lai."""
        wb_co_tier = world_bank.rename(
            columns={"NY.GDP.PCAP.PP.KD": "gdp_per_capita_ppp_2021"}
        ).copy()
        wb_co_tier["gdp_tier"] = [
            "Q2_trung_binh_thap",
            "Q2_trung_binh_thap",
            "Q1_thap",
            "Q4_cao",
        ]
        kq = tao_pt().hop_nhat_gdp(ember, wb_co_tier)
        assert "gdp_tier" in kq.columns
        assert (
            lay(kq, "ISO 3 code", "VNM", "gdp_tier", Year=2020)
            == "Q2_trung_binh_thap"
        )
        assert pd.isna(lay(kq, "ISO 3 code", "KHM", "gdp_tier", Year=2020))

    def test_khoa_khong_khop_giu_quan_sat_ember_va_gdp_la_nan(
        self, ember: pd.DataFrame, world_bank: pd.DataFrame
    ) -> None:
        """KHM khong co GDP de NaN; THA chi co o World Bank khong xuat hien."""
        kq = tao_pt().hop_nhat_gdp(ember, world_bank)
        assert len(kq[kq["ISO 3 code"] == "KHM"]) == 1
        assert np.isnan(lay(kq, "ISO 3 code", "KHM", "NY.GDP.PCAP.PP.KD", Year=2020))
        assert "THA" not in set(kq["ISO 3 code"])

    def test_nam_khong_khop_cho_cung_quoc_gia(
        self, ember: pd.DataFrame, world_bank: pd.DataFrame
    ) -> None:
        """Cung quoc gia nhung lech nam thi GDP la NaN."""
        world_bank.loc[world_bank["countryiso3code"] == "LAO", "date"] = "2018"
        kq = tao_pt().hop_nhat_gdp(ember, world_bank)
        assert np.isnan(lay(kq, "ISO 3 code", "LAO", "NY.GDP.PCAP.PP.KD", Year=2020))
        assert len(kq) == len(ember)

    def test_gdp_thieu_giu_nan_va_khong_dien(
        self, ember: pd.DataFrame, world_bank: pd.DataFrame
    ) -> None:
        """GDP thieu o World Bank van giu nguyen NaN sau khi ghep."""
        world_bank.loc[
            world_bank["countryiso3code"] == "LAO", "NY.GDP.PCAP.PP.KD"
        ] = None
        kq = tao_pt().hop_nhat_gdp(ember, world_bank)
        assert np.isnan(lay(kq, "ISO 3 code", "LAO", "NY.GDP.PCAP.PP.KD", Year=2020))
        assert lay(kq, "ISO 3 code", "VNM", "NY.GDP.PCAP.PP.KD", Year=2020) == 11.0

    def test_gdp_dang_chu_duoc_ep_thanh_nan(
        self, ember: pd.DataFrame, world_bank: pd.DataFrame
    ) -> None:
        """Gia tri GDP khong phai so duoc ep thanh NaN."""
        world_bank["NY.GDP.PCAP.PP.KD"] = world_bank["NY.GDP.PCAP.PP.KD"].astype(
            object
        )
        world_bank.loc[
            world_bank["countryiso3code"] == "LAO", "NY.GDP.PCAP.PP.KD"
        ] = "n/a"
        kq = tao_pt().hop_nhat_gdp(ember, world_bank)
        assert np.isnan(lay(kq, "ISO 3 code", "LAO", "NY.GDP.PCAP.PP.KD", Year=2020))

    def test_chuan_hoa_iso3_va_kieu_nam(
        self, ember: pd.DataFrame, world_bank: pd.DataFrame
    ) -> None:
        """Chuan hoa ma ISO3 chu thuong/khoang trang va nam kieu int."""
        ember["ISO 3 code"] = [" vnm", "VNM ", "lao", "khm"]
        world_bank["date"] = world_bank["date"].astype(int)
        kq = tao_pt().hop_nhat_gdp(ember, world_bank)
        assert kq["NY.GDP.PCAP.PP.KD"].notna().sum() == 3

    def test_chap_nhan_ten_cot_gdp_la_value(
        self, ember: pd.DataFrame, world_bank: pd.DataFrame
    ) -> None:
        """Chap nhan cot GDP ten 'value' va chuan hoa sang world_bank_api.chi_so."""
        world_bank = world_bank.rename(columns={"NY.GDP.PCAP.PP.KD": "value"})
        kq = tao_pt().hop_nhat_gdp(ember, world_bank)
        assert lay(kq, "ISO 3 code", "LAO", "NY.GDP.PCAP.PP.KD", Year=2020) == 5.0

    def test_dung_df_luc_khoi_tao_khi_khong_truyen_tham_so(
        self, ember: pd.DataFrame, world_bank: pd.DataFrame
    ) -> None:
        """Goi hop_nhat_gdp() khong tham so dung df da nap trong __init__."""
        kq = tao_pt(df_yearly=ember, df_world_bank=world_bank).hop_nhat_gdp()
        assert len(kq) == len(ember)

    def test_khong_lam_thay_doi_hai_dataframe_dau_vao(
        self, ember: pd.DataFrame, world_bank: pd.DataFrame
    ) -> None:
        """Hop nhat GDP khong duoc sua doi hai DataFrame dau vao."""
        ember_goc, wb_goc = ember.copy(deep=True), world_bank.copy(deep=True)
        tao_pt().hop_nhat_gdp(ember, world_bank)
        assert_frame_equal(ember, ember_goc)
        assert_frame_equal(world_bank, wb_goc)

    def test_khoa_trung_trong_ember(
        self, ember: pd.DataFrame, world_bank: pd.DataFrame
    ) -> None:
        """Trung khoa trong Ember phat LoiDinhDangDuLieu."""
        ember_trung = pd.concat([ember, ember.iloc[[0]]], ignore_index=True)
        with pytest.raises(LoiDinhDangDuLieu, match="Ember.*trung"):
            tao_pt().hop_nhat_gdp(ember_trung, world_bank)

    def test_khoa_trung_trong_world_bank(
        self, ember: pd.DataFrame, world_bank: pd.DataFrame
    ) -> None:
        """Trung khoa trong World Bank phat LoiDinhDangDuLieu."""
        wb_trung = pd.concat([world_bank, world_bank.iloc[[0]]], ignore_index=True)
        with pytest.raises(LoiDinhDangDuLieu, match="World Bank.*trung"):
            tao_pt().hop_nhat_gdp(ember, wb_trung)

    def test_khoa_trung_sau_khi_chuan_hoa_iso3(
        self, ember: pd.DataFrame, world_bank: pd.DataFrame
    ) -> None:
        """Trung khoa sau chuan hoa chu hoa/khoang trang phat LoiDinhDangDuLieu."""
        ember.loc[0, "ISO 3 code"] = "vnm"
        ember.loc[1, "ISO 3 code"] = "VNM "
        ember.loc[1, "Year"] = 2019
        with pytest.raises(LoiDinhDangDuLieu, match="trung"):
            tao_pt().hop_nhat_gdp(ember, world_bank)

    def test_nam_khong_hop_le_trong_ember(
        self, ember: pd.DataFrame, world_bank: pd.DataFrame
    ) -> None:
        """Gia tri nam khong hop le trong Ember phat LoiDinhDangDuLieu."""
        ember["Year"] = ember["Year"].astype(object)
        ember.loc[0, "Year"] = "khong ro"
        with pytest.raises(LoiDinhDangDuLieu, match="Ember.*khong hop le"):
            tao_pt().hop_nhat_gdp(ember, world_bank)

    def test_nam_khong_hop_le_trong_world_bank(
        self, ember: pd.DataFrame, world_bank: pd.DataFrame
    ) -> None:
        """Gia tri nam khong hop le trong World Bank phat LoiDinhDangDuLieu."""
        world_bank.loc[0, "date"] = "n/a"
        with pytest.raises(LoiDinhDangDuLieu, match="World Bank.*khong hop le"):
            tao_pt().hop_nhat_gdp(ember, world_bank)

    def test_thieu_cot_gdp(
        self, ember: pd.DataFrame, world_bank: pd.DataFrame
    ) -> None:
        """Thieu cot GDP phat LoiThieuCot."""
        with pytest.raises(LoiThieuCot, match="GDP"):
            tao_pt().hop_nhat_gdp(
                ember, world_bank.drop(columns=["NY.GDP.PCAP.PP.KD"])
            )

    def test_thieu_cot_iso3_world_bank(
        self, ember: pd.DataFrame, world_bank: pd.DataFrame
    ) -> None:
        """Thieu cot ISO3 trong World Bank phat LoiThieuCot."""
        with pytest.raises(LoiThieuCot, match="ISO3"):
            tao_pt().hop_nhat_gdp(
                ember, world_bank.drop(columns=["countryiso3code"])
            )

    def test_thieu_cot_nam_ember(
        self, ember: pd.DataFrame, world_bank: pd.DataFrame
    ) -> None:
        """Thieu cot Year trong Ember phat LoiThieuCot."""
        with pytest.raises(LoiThieuCot, match="Year"):
            tao_pt().hop_nhat_gdp(ember.drop(columns=["Year"]), world_bank)

    def test_dataframe_ember_rong(self, world_bank: pd.DataFrame) -> None:
        """Bang Ember rong phat LoiDuLieuRong."""
        with pytest.raises(LoiDuLieuRong, match="Ember.*rong"):
            tao_pt().hop_nhat_gdp(pd.DataFrame(), world_bank)

    def test_dataframe_world_bank_rong(self, ember: pd.DataFrame) -> None:
        """Bang World Bank rong phat LoiDuLieuRong."""
        with pytest.raises(LoiDuLieuRong, match="World Bank.*rong"):
            tao_pt().hop_nhat_gdp(ember, pd.DataFrame())

    def test_khong_truyen_df_nao_va_khoi_tao_none(self) -> None:
        """Khong truyen du lieu va khoi tao None phat LoiDuLieuRong."""
        with pytest.raises(LoiDuLieuRong, match="rong"):
            tao_pt().hop_nhat_gdp()


# ===========================================================================
# Quy trinh day du: tong_hop() va tich hop voi lam_sach.py
# ===========================================================================
class TestTongHopToanBo:
    """Kiem thu quy trinh day du tong_hop() va khop dau ra tu lam_sach.py."""

    @pytest.fixture
    def wb(self) -> pd.DataFrame:
        """Bang World Bank mau."""
        return pd.DataFrame(
            {
                "countryiso3code": ["VNM", "LAO"],
                "date": ["2020", "2020"],
                "value": [10500.0, 8000.0],
            }
        )

    def test_tu_du_lieu_thang(self, wb: pd.DataFrame) -> None:
        """Chay quy trinh tu du lieu thang dang rong -> nam -> ty trong -> GDP."""
        df = pd.concat(
            [
                tao_df_thang("VNM", "Vietnam", 2020, Hydro=1.0, Solar=1.0, Coal=2.0),
                tao_df_thang("KHM", "Cambodia", 2020, Hydro=1.0, Solar=0.0, Coal=3.0),
            ],
            ignore_index=True,
        )
        kq = tao_pt(df_monthly=df, df_world_bank=wb).tong_hop()

        assert len(kq) == 2
        assert lay(kq, "ISO 3 code", "VNM", "Total Generation") == pytest.approx(48.0)
        assert lay(kq, "ISO 3 code", "VNM", "Renewable Share") == pytest.approx(50.0)
        assert lay(kq, "ISO 3 code", "VNM", "NY.GDP.PCAP.PP.KD") == 10500.0
        assert np.isnan(lay(kq, "ISO 3 code", "KHM", "NY.GDP.PCAP.PP.KD"))

    def test_tu_du_lieu_nam_co_san(self, wb: pd.DataFrame) -> None:
        """Chay quy trinh tu du lieu nam dang rong da co san."""
        df_nam = pd.DataFrame(
            {"ISO 3 code": ["LAO"], "Year": [2020], "hydro": [90.0], "coal": [10.0]}
        )
        kq = tao_pt(df_yearly=df_nam, df_world_bank=wb).tong_hop(
            tu_du_lieu_thang=False
        )
        assert len(kq) == 1
        assert kq.loc[0, "Renewable Share"] == pytest.approx(90.0)
        assert kq.loc[0, "NY.GDP.PCAP.PP.KD"] == 8000.0

    def test_dang_dai_di_het_quy_trinh(self) -> None:
        """Du lieu thang dang dai di tron quy trinh tong_hop()."""
        wb = pd.DataFrame(
            {"countryiso3code": ["VNM"], "date": ["2020"], "value": [1.0]}
        )
        kq = tao_pt(df_monthly=tao_df_dai(), df_world_bank=wb).tong_hop()
        assert kq.loc[0, "Renewable Share"] == pytest.approx(50.0)
        assert kq.loc[0, "Wind Share"] == pytest.approx(25.0)
        assert kq.loc[0, "NY.GDP.PCAP.PP.KD"] == 1.0

    def test_tich_hop_truc_tiep_dau_ra_lam_sach(self) -> None:
        """Khop truc tiep dau ra BoLamSachEmberNam, EmberThang va WorldBank."""
        ql = QuanLyCauHinh(TEP_CAU_HINH)
        df_nam_tho = pd.DataFrame(
            [
                {
                    "Area": "France",
                    "ISO 3 code": "FRA",
                    "Year": 2024,
                    "Area type": "Country or economy",
                    "Electricity source": "Nuclear",
                    "Is aggregated source": False,
                    "Generation (TWh)": 350.0,
                },
                {
                    "Area": "France",
                    "ISO 3 code": "FRA",
                    "Year": 2024,
                    "Area type": "Country or economy",
                    "Electricity source": "Hydro",
                    "Is aggregated source": False,
                    "Generation (TWh)": 60.0,
                },
                {
                    "Area": "France",
                    "ISO 3 code": "FRA",
                    "Year": 2024,
                    "Area type": "Country or economy",
                    "Electricity source": "Gas",
                    "Is aggregated source": False,
                    "Generation (TWh)": 20.0,
                },
                {
                    "Area": "France",
                    "ISO 3 code": "FRA",
                    "Year": 2024,
                    "Area type": "Country or economy",
                    "Electricity source": "Net imports",
                    "Is aggregated source": False,
                    "Generation (TWh)": -80.0,
                },
            ]
        )
        df_thang_tho = pd.DataFrame(
            [
                {
                    "Area": "France",
                    "ISO 3 code": "FRA",
                    "Date": "2024-07-01",
                    "Area type": "Country or economy",
                    "Electricity source": "Solar",
                    "Is aggregated source": False,
                    "Generation (TWh)": 5.0,
                },
                {
                    "Area": "France",
                    "ISO 3 code": "FRA",
                    "Date": "2024-07-01",
                    "Area type": "Country or economy",
                    "Electricity source": "Nuclear",
                    "Is aggregated source": False,
                    "Generation (TWh)": 20.0,
                },
            ]
        )
        df_wb_tho = pd.DataFrame(
            [
                {
                    "countryiso3code": "FRA",
                    "country_name": "France",
                    "indicator_id": "NY.GDP.PCAP.PP.KD",
                    "date": 2024,
                    "value": 55000.0,
                },
                {
                    "countryiso3code": "DEU",
                    "country_name": "Germany",
                    "indicator_id": "NY.GDP.PCAP.PP.KD",
                    "date": 2024,
                    "value": 60000.0,
                },
                {
                    "countryiso3code": "TUR",
                    "country_name": "Turkiye",
                    "indicator_id": "NY.GDP.PCAP.PP.KD",
                    "date": 2024,
                    "value": 39000.0,
                },
                {
                    "countryiso3code": "VNM",
                    "country_name": "Vietnam",
                    "indicator_id": "NY.GDP.PCAP.PP.KD",
                    "date": 2024,
                    "value": 15000.0,
                },
            ]
        )

        df_nam_sach = BoLamSachEmberNam(ql).lam_sach(df_nam_tho)
        df_thang_sach = BoLamSachEmberThang(ql).lam_sach(df_thang_tho)
        df_wb_sach = BoLamSachWorldBank(ql).lam_sach(df_wb_tho)

        pt = TongHopDienGdp(df_thang_sach, df_nam_sach, df_wb_sach, config=ql)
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


def _tao_bang_tra_loi_mau() -> pd.DataFrame:
    """Tao bang du lieu mau co du cot ty trong va gdp_tier."""
    return pd.DataFrame(
        [
            {
                "country": "A",
                "iso3": "AAA",
                "Year": 2000,
                "hydro": 8.0,
                "wind": 1.0,
                "solar": 0.0,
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
                "country": "B",
                "iso3": "BBB",
                "Year": 2025,
                "hydro": 10.0,
                "wind": 50.0,
                "solar": 10.0,
                "Renewable Generation": 70.0,
                "Fossil Generation": 30.0,
                "Total Generation": 100.0,
                "Renewable Share": 70.0,
                "Fossil Share": 30.0,
                "Hydro Share": 10.0,
                "Wind Share": 50.0,
                "Solar Share": 10.0,
                "gdp_tier": "Q4_cao",
            },
        ]
    )


def test_tong_hop_truong_hop_thuong() -> None:
    """Truong hop thuong: tong_hop(df, theo) nhom dung va tinh ty trong tong."""
    df = pd.DataFrame(
        {
            "Year": [2024, 2024, 2025],
            "Total Generation": [100.0, 100.0, 50.0],
            "Renewable Generation": [20.0, 30.0, 25.0],
            "Renewable Share": [20.0, 30.0, 50.0],
        }
    )
    kq = tong_hop(df, theo=["Year"])
    assert kq.loc[kq["Year"] == 2024, "so_ban_ghi"].iloc[0] == 2
    assert kq.loc[kq["Year"] == 2024, "ty_trong_tai_tao_tong_pct"].iloc[0] == (
        pytest.approx(25.0)
    )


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
    """Truong hop thuong: tra_loi_cau_hoi tra du chi so xu huong va nhanh khong tier."""
    df = _tao_bang_tra_loi_mau()
    kq = tra_loi_cau_hoi(df)
    assert kq["nam_bat_dau"] == 2000 and kq["nam_ket_thuc"] == 2025
    assert kq["tai_tao_dau_ky_pct"] == pytest.approx(90.0)
    assert kq["tai_tao_cuoi_ky_pct"] == pytest.approx(70.0)

    kq_khong_tier = tra_loi_cau_hoi(df.drop(columns=["gdp_tier"]))
    assert kq_khong_tier["chenh_lech_gdp_trung_vi_pp"] is None
    assert kq_khong_tier["chenh_lech_gdp_cuoi_ky_pp"] is None


def test_tra_loi_cau_hoi_ca_bien() -> None:
    """Ca bien: tra_loi_cau_hoi phat dung ngoai le voi rong, thieu cot, toan NA."""
    with pytest.raises(LoiDuLieuRong):
        tra_loi_cau_hoi(pd.DataFrame())
    with pytest.raises(LoiThieuCot):
        tra_loi_cau_hoi(pd.DataFrame({"Year": [2024]}))

    df_toan_na = _tao_bang_tra_loi_mau().copy()
    df_toan_na["Renewable Share"] = pd.NA
    with pytest.raises(LoiDinhDangDuLieu):
        tra_loi_cau_hoi(df_toan_na)
