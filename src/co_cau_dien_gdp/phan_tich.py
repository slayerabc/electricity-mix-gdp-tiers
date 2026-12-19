"""Lop tong hop san luong dien theo nam, theo mua, tinh ty trong, ghep GDP
va doi chieu Monthly - Yearly.

Quy uoc: phan phu thuoc cau hinh/trang thai nam trong TongHopDienGdp; cac ham thuan
(tinh_tong, chia_phan_tram, tinh_chenh_lech, thong_ke_chenh_lech) la ham cap module.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .cau_hinh import QuanLyCauHinh
from .lop_co_so import (
    LoiDinhDangDuLieu,
    LoiDuLieuRong,
    LoiThieuCot,
)

NHAT_KY = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DUONG_DAN_CAU_HINH_MAC_DINH = PROJECT_ROOT/"cau_hinh.yaml"

SO_THANG_MOT_NAM = 12
COT_ISO3_UNG_VIEN = ["ISO 3 code", "iso3", "countryiso3code", "Country Code"]
COT_NAM_UNG_VIEN = ["Year", "year"]
COT_QUOC_GIA_UNG_VIEN = ["Country", "country", "Area", "country_name"]
COT_KHOA_DOI_CHIEU = ["iso3", "year", "source"]

COT_BAT_BUOC_PHAN_TICH_GDP = [
    "iso3",
    "Total Generation",
    "Renewable Share",
    "Fossil Share",
    "Hydro Share",
    "Wind Share",
    "Solar Share",
    "gdp_tier",
]
COT_NGUON_CHINH_MAC_DINH = [
    "Hydro Share",
    "Wind Share",
    "Solar Share",
    "Fossil Share",
]
NHAN_NHOM_GDP_MAC_DINH = [
    "Q1_thap",
    "Q2_trung_binh_thap",
    "Q3_trung_binh_cao",
    "Q4_cao",
]

COT_BAT_BUOC_PHAN_TICH_NAM = [
    "country",
    "iso3",
    "Total Generation",
    "Renewable Generation",
    "Fossil Generation",
    "Renewable Share",
    "Fossil Share",
    "Hydro Share",
    "Wind Share",
    "Solar Share",
]


def tai_cau_hinh(
    duong_dan: str | Path = DUONG_DAN_CAU_HINH_MAC_DINH,
) -> dict[str, Any]:
    """Doc tep cau hinh YAML qua QuanLyCauHinh va tra ve tu dien tham so.

    Tham so:
        duong_dan: Duong dan tuong doi toi tep cau_hinh.yaml.

    Tra ve:
        Tu dien chua toan bo tham so cau hinh da kiem tra.

    Ngoai le:
        CauHinhError: Khi tep cau hinh khong ton tai hoac sai cu phap YAML.
    """
    return QuanLyCauHinh(duong_dan).du_lieu


def tinh_tong(df: pd.DataFrame, cot: list[str]) -> pd.Series:
    """Cong cac cot theo tung dong; neu tat ca deu thieu (NaN) thi tra ve NaN.

    Tham so:
        df: Bang du lieu chua cac cot can cong.
        cot: Danh sach ten cot can tinh tong theo hang.

    Tra ve:
        Series tong theo hang (kieu float).

    Ngoai le:
        Khong phat ngoai le chu dong.
    """
    if not cot:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return df[cot].sum(axis=1, min_count=1)


def chia_phan_tram(tu_so: pd.Series, mau_so: pd.Series) -> pd.Series:
    """Tinh tu_so / mau_so * 100 bang NumPy; mau so <= 0 hoac thieu tra ve NaN.

    Tham so:
        tu_so: Series gia tri tu so.
        mau_so: Series gia tri mau so.

    Tra ve:
        Series ty trong don vi phan tram (%).

    Ngoai le:
        Khong phat ngoai le chu dong.
    """
    tu = tu_so.to_numpy(dtype=float)
    mau = mau_so.to_numpy(dtype=float)
    hop_le = np.isfinite(tu) & np.isfinite(mau) & (mau > 0)
    ket_qua = np.full(len(tu), np.nan, dtype=float)
    np.divide(tu, mau, out=ket_qua, where=hop_le)
    return pd.Series(ket_qua * 100.0, index=tu_so.index, dtype=float)


# ---------------------------------------------------------------------------
# Ham thuan: chenh lech Monthly - Yearly (nhan bang tu doi_chieu_monthly_yearly)
# ---------------------------------------------------------------------------
def tinh_chenh_lech(
    df_doi_chieu: pd.DataFrame,
    chi_nam_day_du: bool = True,
) -> pd.DataFrame:
    """Them chenh lech tuyet doi (TWh) va tuong doi (%) giua Monthly va Yearly.

    Chenh lech = Monthly - Yearly (duong: Monthly cao hon Yearly). Chenh lech
    tuong doi = chenh lech / |Yearly| * 100; neu Yearly = 0 thi chi tinh 0%
    khi hai ben cung bang 0, con lai la NaN.

    Tham so:
        df_doi_chieu: Ket qua doi_chieu_monthly_yearly().
        chi_nam_day_du: True (mac dinh) chi tinh chenh lech cho nam Monthly
            co du 12 thang; nam thieu thang de NaN de khong lam sai lech
            thong ke. False de tinh cho moi dong co du hai gia tri.

    Tra ve:
        DataFrame moi co them chenh_lech_twh, chenh_lech_pct, so_sanh_hop_le.

    Ngoai le:
        LoiDuLieuRong: Khi bang dau vao rong.
        LoiThieuCot: Khi thieu cot monthly_twh, yearly_twh, day_du_12_thang.
    """
    if df_doi_chieu is None or df_doi_chieu.empty:
        raise LoiDuLieuRong("Bang doi chieu dau vao dang rong.")
    cot_can = {"monthly_twh", "yearly_twh", "day_du_12_thang"}
    cot_thieu = cot_can - set(df_doi_chieu.columns)
    if cot_thieu:
        raise LoiThieuCot(
            f"Bang doi chieu thieu cot: {', '.join(sorted(cot_thieu))}."
        )

    out = df_doi_chieu.copy()
    monthly = pd.to_numeric(out["monthly_twh"], errors="coerce")
    yearly = pd.to_numeric(out["yearly_twh"], errors="coerce")

    hop_le = monthly.notna() & yearly.notna()
    if chi_nam_day_du:
        hop_le &= out["day_du_12_thang"].astype(bool)

    chenh_lech = (monthly - yearly).where(hop_le)
    phan_tram = chia_phan_tram(chenh_lech, yearly.abs())
    hai_ben_bang_0 = hop_le & (monthly == 0) & (yearly == 0)
    phan_tram = phan_tram.mask(hai_ben_bang_0, 0.0)

    out["chenh_lech_twh"] = chenh_lech
    out["chenh_lech_pct"] = phan_tram
    out["so_sanh_hop_le"] = hop_le
    return out


def thong_ke_chenh_lech(
    df_chenh_lech: pd.DataFrame,
    nguong_pct: float = 5.0,
) -> dict[str, pd.DataFrame]:
    """Thong ke chenh lech theo nguon dien, quoc gia va nam.

    Chi dung cac dong so_sanh_hop_le = True. Moi bang thong ke gom: so_quan_sat,
    chenh_lech_tb_twh (co dau, the hien xu huong lech), mae_twh (trung binh
    tri tuyet doi), chenh_lech_max_twh, chenh_lech_tb_pct (co dau), mape_pct,
    chenh_lech_trung_vi_pct, chenh_lech_max_pct, so_vuot_nguong,
    ty_le_vuot_nguong_pct va so_khong_xac_dinh_pct.

    Dong co Yearly = 0 nhung Monthly khac 0 khong co chenh lech % (mau so bang 0):
    chung van duoc tinh vao so_quan_sat va cac cot TWh, nhung khong vao cac cot %
    ma duoc dem rieng o so_khong_xac_dinh_pct de khong bi bo sot am tham.
    ty_le_vuot_nguong_pct chi tinh tren cac dong xac dinh duoc %.

    Tham so:
        df_chenh_lech: Ket qua tinh_chenh_lech().
        nguong_pct: Nguong |chenh lech %| de dem quan sat bat thuong.

    Tra ve:
        Tu dien gom 'theo_nguon', 'theo_quoc_gia', 'theo_nam'.

    Ngoai le:
        LoiDuLieuRong: Khi bang dau vao rong hoac khong co dong hop le.
        LoiThieuCot: Khi chua chay tinh_chenh_lech().
    """
    if df_chenh_lech is None or df_chenh_lech.empty:
        raise LoiDuLieuRong("Bang chenh lech dau vao dang rong.")
    cot_can = {
        "source",
        "iso3",
        "year",
        "chenh_lech_twh",
        "chenh_lech_pct",
        "so_sanh_hop_le",
    }
    cot_thieu = cot_can - set(df_chenh_lech.columns)
    if cot_thieu:
        raise LoiThieuCot(
            f"Bang chenh lech thieu cot: {', '.join(sorted(cot_thieu))}. "
            "Hay chay tinh_chenh_lech() truoc."
        )

    du_lieu = df_chenh_lech[df_chenh_lech["so_sanh_hop_le"].astype(bool)].copy()
    if du_lieu.empty:
        raise LoiDuLieuRong(
            "Khong co dong so sanh hop le de thong ke (kiem tra so thang "
            "va du lieu Yearly)."
        )
    du_lieu["_abs_twh"] = du_lieu["chenh_lech_twh"].abs()
    du_lieu["_abs_pct"] = du_lieu["chenh_lech_pct"].abs()
    du_lieu["_co_pct"] = du_lieu["_abs_pct"].notna().astype(int)
    du_lieu["_vuot"] = (du_lieu["_abs_pct"] > nguong_pct).astype(int)

    def thong_ke(khoa: list[str]) -> pd.DataFrame:
        """Tinh cac chi so thong ke chenh lech theo nhom khoa chi dinh.

        Tham so:
            khoa: Danh sach ten cot dung de nhom khi tinh thong ke.

        Tra ve:
            Bang DataFrame tong hop MAE, MAPE, trung vi va ty le vuot nguong.

        Ngoai le:
            Khong phat ngoai le chu dong.
        """
        kq = du_lieu.groupby(khoa, dropna=False).agg(
            so_quan_sat=("chenh_lech_twh", "size"),
            so_co_pct=("_co_pct", "sum"),
            chenh_lech_tb_twh=("chenh_lech_twh", "mean"),
            mae_twh=("_abs_twh", "mean"),
            chenh_lech_max_twh=("_abs_twh", "max"),
            chenh_lech_tb_pct=("chenh_lech_pct", "mean"),
            mape_pct=("_abs_pct", "mean"),
            chenh_lech_trung_vi_pct=("_abs_pct", "median"),
            chenh_lech_max_pct=("_abs_pct", "max"),
            so_vuot_nguong=("_vuot", "sum"),
        )
        kq["so_khong_xac_dinh_pct"] = kq["so_quan_sat"] - kq["so_co_pct"]
        kq["ty_le_vuot_nguong_pct"] = (
            kq["so_vuot_nguong"] / kq["so_co_pct"].where(kq["so_co_pct"] > 0) * 100
        )
        return kq.drop(columns="so_co_pct").reset_index()

    khoa_nuoc = ["country", "iso3"] if "country" in du_lieu.columns else ["iso3"]
    return {
        "theo_nguon": thong_ke(["source"])
        .sort_values("mape_pct", ascending=False)
        .reset_index(drop=True),
        "theo_quoc_gia": thong_ke(khoa_nuoc)
        .sort_values("mape_pct", ascending=False)
        .reset_index(drop=True),
        "theo_nam": thong_ke(["year"]).sort_values("year").reset_index(drop=True),
    }


class TongHopDienGdp:
    """Tong hop san luong dien theo nam/mua, tinh ty trong va ghep GDP World Bank.

    Tham so:
        df_monthly: Bang du lieu Ember Monthly da lam sach.
        df_yearly: Bang du lieu Ember Yearly da lam sach.
        df_world_bank: Bang du lieu World Bank GDP PPP da lam sach.
        config: QuanLyCauHinh, dict, duong dan tep cau_hinh.yaml hoac None.

    Tra ve:
        Doi tuong TongHopDienGdp.

    Ngoai le:
        LoiDinhDangDuLieu: Khi cau hinh thieu tham so bat buoc hoac sai kieu.
        CauHinhError: Khi tep cau hinh khong ton tai hoac sai cu phap YAML.
    """

    def __init__(
        self,
        df_monthly: pd.DataFrame | None = None,
        df_yearly: pd.DataFrame | None = None,
        df_world_bank: pd.DataFrame | None = None,
        config: QuanLyCauHinh | dict[str, Any] | str | Path | None = None,
    ) -> None:
        """Khoi tao bo tong hop dien - GDP bang toan bo tham so tu cau_hinh.yaml.

        Tham so:
            df_monthly: Bang Ember Monthly da lam sach.
            df_yearly: Bang Ember Yearly da lam sach.
            df_world_bank: Bang World Bank da lam sach.
            config: QuanLyCauHinh, dict, duong dan cau_hinh.yaml hoac None.

        Tra ve:
            Khong tra ve gia tri.

        Ngoai le:
            LoiDinhDangDuLieu: Khi cau hinh sai kieu hoac thieu khoa bat buoc.
            CauHinhError: Khi tep cau hinh khong hop le.
        """
        self.df_monthly = df_monthly
        self.df_yearly = df_yearly
        self.df_world_bank = df_world_bank

        if isinstance(config, QuanLyCauHinh):
            self._quan_ly_cau_hinh: QuanLyCauHinh | None = config
            self.config = config.du_lieu
        elif isinstance(config, dict):
            self._quan_ly_cau_hinh = None
            self.config = config
        elif config is None or isinstance(config, (str, Path)):
            self._quan_ly_cau_hinh = QuanLyCauHinh(
                config or DUONG_DAN_CAU_HINH_MAC_DINH
            )
            self.config = self._quan_ly_cau_hinh.du_lieu
        else:
            raise LoiDinhDangDuLieu(
                "config phai la QuanLyCauHinh, dict, str, Path hoac None."
            )

        cfg = self._lay_muc_dict(self.config, "phan_tich")
        doc_cfg = self._lay_muc_dict(self.config, "doc_du_lieu")
        cot_cfg = self._lay_muc_dict(self.config, "cot")
        wb_cfg = self._lay_muc_dict(self.config, "world_bank_api")

        self.nguon_tai_tao = self._doc_danh_sach_chuoi(
            cfg, "nguon_tai_tao", "phan_tich.nguon_tai_tao"
        )
        self.nguon_hoa_thach = self._doc_danh_sach_chuoi(
            cfg, "nguon_hoa_thach", "phan_tich.nguon_hoa_thach"
        )
        self.nguon_hat_nhan = self._doc_danh_sach_chuoi(
            cfg, "nguon_hat_nhan", "phan_tich.nguon_hat_nhan"
        )
        self.nguon_chinh = self._doc_danh_sach_chuoi(
            cfg, "nguon_chinh", "phan_tich.nguon_chinh"
        )
        self.nguon_khong_tinh_noi_dia = frozenset(
            self._doc_danh_sach_chuoi(
                cfg, "nguon_khong_tinh_noi_dia", "phan_tich.nguon_khong_tinh_noi_dia"
            )
        )

        bang_chuan_hoa = cfg.get("chuan_hoa_nguon")
        if not isinstance(bang_chuan_hoa, dict) or not bang_chuan_hoa:
            raise LoiDinhDangDuLieu(
                "Thieu muc 'phan_tich.chuan_hoa_nguon' trong cau hinh."
            )
        self.chuan_hoa_nguon = {
            str(k).strip().lower(): str(v).strip().lower()
            for k, v in bang_chuan_hoa.items()
        }

        bang_trung = cfg.get("nguon_tong_hop_trung")
        if not isinstance(bang_trung, dict) or not bang_trung:
            raise LoiDinhDangDuLieu(
                "Thieu muc 'phan_tich.nguon_tong_hop_trung' trong cau hinh."
            )
        self.nguon_tong_hop_trung: dict[str, tuple[str, ...]] = {}
        for cha, ds in bang_trung.items():
            if not isinstance(ds, list) or not ds:
                raise LoiDinhDangDuLieu(
                    f"Muc 'phan_tich.nguon_tong_hop_trung.{cha}' phai la danh sach "
                    "khong rong."
                )
            self.nguon_tong_hop_trung[str(cha).strip().lower()] = tuple(
                str(c).strip().lower() for c in ds
            )

        bang_mua = cfg.get("mua")
        if not isinstance(bang_mua, dict) or not bang_mua:
            raise LoiDinhDangDuLieu("Thieu muc 'phan_tich.mua' trong cau hinh.")
        try:
            self.quy_uoc_mua = {
                int(str(t).strip()): str(m).strip() for t, m in bang_mua.items()
            }
        except ValueError as exc:
            raise LoiDinhDangDuLieu(
                "Khoa thang trong 'phan_tich.mua' phai la so nguyen."
            ) from exc

        self.so_thang_moi_mua: dict[str, int] = (
            pd.Series(self.quy_uoc_mua).value_counts().to_dict()
        )

        if "ember_chi_lay_nguon_thanh_phan" not in doc_cfg:
            raise LoiDinhDangDuLieu(
                "Thieu 'doc_du_lieu.ember_chi_lay_nguon_thanh_phan' trong cau hinh."
            )
        chi_lay_tp = doc_cfg["ember_chi_lay_nguon_thanh_phan"]
        if not isinstance(chi_lay_tp, bool):
            raise LoiDinhDangDuLieu(
                "Gia tri 'doc_du_lieu.ember_chi_lay_nguon_thanh_phan' phai la bool."
            )
        self.chi_lay_nguon_thanh_phan = chi_lay_tp
        self.nguon_tong_hop_giu_lai = frozenset(
            self._doc_danh_sach_chuoi(
                doc_cfg,
                "ember_nguon_tong_hop_giu_lai",
                "doc_du_lieu.ember_nguon_tong_hop_giu_lai",
            )
        )

        chi_so_raw = wb_cfg.get("chi_so")
        if not isinstance(chi_so_raw, str) or not chi_so_raw.strip():
            raise LoiDinhDangDuLieu("Thieu 'world_bank_api.chi_so' trong cau hinh.")
        self.chi_so_gdp = chi_so_raw.strip()

        cot_bo_qua = self._doc_danh_sach_chuoi(
            cot_cfg, "khong_phai_nguon", "cot.khong_phai_nguon"
        )
        self.cot_khong_phai_nguon = frozenset(cot_bo_qua) | {self.chi_so_gdp.lower()}

    def __repr__(self) -> str:
        """Tra ve chuoi mo ta ngan gon so dong cac bang cua TongHopDienGdp.

        Tham so:
            Khong co tham so.

        Tra ve:
            Chuoi mo ta kich thuoc bang thang, bang nam va bang World Bank.

        Ngoai le:
            Khong phat ngoai le.
        """
        n_m = len(self.df_monthly) if self.df_monthly is not None else 0
        n_y = len(self.df_yearly) if self.df_yearly is not None else 0
        n_w = len(self.df_world_bank) if self.df_world_bank is not None else 0
        return (
            f"TongHopDienGdp(so_dong_thang={n_m}, "
            f"so_dong_nam={n_y}, so_dong_wb={n_w})"
        )

    def __eq__(self, doi_tuong_khac: object) -> bool:
        """So sanh hai TongHopDienGdp theo quy uoc nguon, mua va chi so GDP.

        Tham so:
            doi_tuong_khac: Doi tuong can so sanh.

        Tra ve:
            True neu cung lop va cung cau hinh phan tich.

        Ngoai le:
            Khong phat ngoai le.
        """
        if type(self) is not type(doi_tuong_khac):
            return False
        return (
            self.nguon_tai_tao == doi_tuong_khac.nguon_tai_tao
            and self.nguon_hoa_thach == doi_tuong_khac.nguon_hoa_thach
            and self.nguon_hat_nhan == doi_tuong_khac.nguon_hat_nhan
            and self.quy_uoc_mua == doi_tuong_khac.quy_uoc_mua
            and self.chi_so_gdp == doi_tuong_khac.chi_so_gdp
        )

    @staticmethod
    def _lay_muc_dict(du_lieu: dict[str, Any], khoa: str) -> dict[str, Any]:
        """Lay mot muc bat buoc dang tu dien tu cau hinh YAML."""
        muc = du_lieu.get(khoa)
        if not isinstance(muc, dict):
            raise LoiDinhDangDuLieu(f"Thieu muc '{khoa}' hop le trong cau hinh.")
        return muc

    @staticmethod
    def _doc_danh_sach_chuoi(
        muc: dict[str, Any],
        khoa: str,
        duong_dan_khoa: str,
    ) -> list[str]:
        """Doc danh sach chuoi khong rong (chu thuong) tu cau hinh YAML."""
        ds = muc.get(khoa)
        if not isinstance(ds, list) or not ds:
            raise LoiDinhDangDuLieu(
                f"Thieu danh sach '{duong_dan_khoa}' trong cau hinh."
            )
        ket_qua = [str(item).strip().lower() for item in ds]
        if any(not item for item in ket_qua):
            raise LoiDinhDangDuLieu(
                f"Danh sach '{duong_dan_khoa}' chua phan tu rong."
            )
        return ket_qua

    @staticmethod
    def _tim_cot(df: pd.DataFrame, ung_vien: list[str], mo_ta: str) -> str:
        """Tra ve ten cot dau tien trong danh sach ung vien co mat trong df."""
        for col in ung_vien:
            if col in df.columns:
                return col
        raise LoiThieuCot(
            f"Thieu cot {mo_ta}. Cac ten hop le: {', '.join(ung_vien)}."
        )

    def _lay_cot_nguon(self, df: pd.DataFrame) -> list[str]:
        """Lay cac cot so la san luong dien noi dia theo cau_hinh.yaml."""
        cot_nguon: list[str] = []
        for col in df.columns:
            ten = str(col).strip().lower()
            if (
                ten.startswith("_")
                or ten in self.cot_khong_phai_nguon
                or ten in self.nguon_khong_tinh_noi_dia
                or ten.endswith("share")
            ):
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                cot_nguon.append(col)
        return cot_nguon

    def _loai_nguon_cha_trung(
        self,
        df: pd.DataFrame,
        khoa: list[str],
    ) -> pd.DataFrame:
        """Bo nguon cha neu cung khoa da co nguon con (theo cau_hinh.yaml)."""
        if df.empty:
            return df
        giu_dong = [True] * len(df)
        cac_khoa = list(zip(*(df[c] for c in khoa)))
        for cha, tap_con in self.nguon_tong_hop_trung.items():
            con = df[df["_source_goc"].isin(tap_con)]
            if con.empty:
                continue
            khoa_co_con = set(zip(*(con[c] for c in khoa)))
            for i, (nguon, cap) in enumerate(zip(df["_source_goc"], cac_khoa)):
                if nguon == cha and cap in khoa_co_con:
                    giu_dong[i] = False
        return df.loc[pd.Series(giu_dong, index=df.index, dtype=bool)].copy()

    def _chuyen_sang_dang_rong(
        self,
        df: pd.DataFrame,
        khoa: list[str],
    ) -> tuple[pd.DataFrame, list[str]]:
        """Doi du lieu dang dai (source, generation_twh) sang dang rong theo khoa."""
        ban = df.copy()
        ban["_source_goc"] = ban["source"].astype("string").str.strip().str.lower()

        if self.chi_lay_nguon_thanh_phan:
            for cot_agg in ("is_aggregated_source", "Is aggregated source"):
                if cot_agg in ban.columns:
                    la_tong_hop = (
                        ban[cot_agg]
                        .astype(str)
                        .str.strip()
                        .str.lower()
                        .isin({"true", "1", "yes"})
                    )
                    la_giu_lai = ban["_source_goc"].isin(self.nguon_tong_hop_giu_lai)
                    ban = ban[(~la_tong_hop) | la_giu_lai].copy()
                    break

        ban = self._loai_nguon_cha_trung(ban, khoa=khoa)
        ban["_source"] = ban["_source_goc"].map(
            lambda s: self.chuan_hoa_nguon.get(s, s) if pd.notna(s) else pd.NA
        )
        ban["generation_twh"] = pd.to_numeric(ban["generation_twh"], errors="coerce")

        # Loai cac nguon khong tinh vao phat dien noi dia theo cau_hinh.yaml
        ban = ban[
            ban["_source"].notna()
            & (~ban["_source"].isin(self.nguon_khong_tinh_noi_dia))
        ].copy()
        if ban.empty:
            raise LoiDuLieuRong(
                "Khong con ban ghi phat dien noi dia hop le sau khi chuan hoa."
            )

        rong = (
            ban.groupby(khoa + ["_source"], dropna=False)["generation_twh"]
            .sum(min_count=1)
            .unstack("_source")
        )
        rong.columns.name = None
        rong = rong.reset_index()

        cot_nguon = [c for c in rong.columns if c not in khoa]
        return rong, cot_nguon

    def _chuan_bi_df_thang(
        self,
        df: pd.DataFrame | None,
    ) -> tuple[pd.DataFrame, str, str, list[str]]:
        """Kiem tra cot, chuan hoa kieu, them _year/_month va chuyen dang rong."""
        if df is None or df.empty:
            raise LoiDuLieuRong("DataFrame thang dau vao rong hoac khong hop le.")

        col_country = self._tim_cot(
            df, ["Country", "country", "Area", "country_name"], "ten quoc gia"
        )
        col_iso3 = self._tim_cot(
            df, ["ISO 3 code", "iso3", "countryiso3code", "Country Code"], "ma ISO3"
        )
        col_date = self._tim_cot(df, ["Date", "date"], "ngay/thang")

        out = df.copy()
        out[col_country] = out[col_country].astype("string").str.strip()
        out[col_iso3] = out[col_iso3].astype("string").str.strip().str.upper()
        out[col_date] = pd.to_datetime(out[col_date], format="mixed", errors="coerce")

        if out[col_date].isna().any():
            raise LoiDinhDangDuLieu(
                f"Cot '{col_date}' chua gia tri ngay thang khong hop le."
            )

        out["_year"] = out[col_date].dt.year.astype(int)
        out["_month"] = out[col_date].dt.month.astype(int)

        if "source" in out.columns and "generation_twh" in out.columns:
            khoa = [col_country, col_iso3, col_date, "_year", "_month"]
            out, cot_nguon = self._chuyen_sang_dang_rong(out, khoa=khoa)
        else:
            cot_nguon = self._lay_cot_nguon(out)
            if not cot_nguon:
                raise LoiThieuCot(
                    "Khong tim thay cot san luong dien hop le trong du lieu thang."
                )
            for c in cot_nguon:
                out[c] = pd.to_numeric(out[c], errors="coerce")

        if out.duplicated(subset=[col_iso3, "_year", "_month"]).any():
            raise LoiDinhDangDuLieu(
                "Phat hien ban ghi trung khoa (ISO 3 code, Year, Month)."
            )

        return out, col_country, col_iso3, cot_nguon

    def _chuan_bi_df_nam(self, df: pd.DataFrame | None) -> pd.DataFrame:
        """Chuan hoa bang Ember Yearly dang dai (tu lam_sach) hoac dang rong."""
        if df is None or df.empty:
            raise LoiDuLieuRong("DataFrame nam dau vao rong hoac khong hop le.")

        col_iso3 = self._tim_cot(
            df, ["ISO 3 code", "iso3", "countryiso3code", "Country Code"], "ma ISO3"
        )
        col_year = self._tim_cot(df, ["Year", "year"], "nam")
        col_country = next(
            (
                c
                for c in ("Country", "country", "Area", "country_name")
                if c in df.columns
            ),
            None,
        )

        out = df.copy()
        if col_country is not None:
            out[col_country] = out[col_country].astype("string").str.strip()
        out[col_iso3] = out[col_iso3].astype("string").str.strip().str.upper()
        nam_so = pd.to_numeric(out[col_year], errors="coerce")
        if nam_so.isna().any():
            raise LoiDinhDangDuLieu(
                f"Cot '{col_year}' chua gia tri nam khong hop le."
            )
        out["Year"] = nam_so.astype(int)

        if "source" in out.columns and "generation_twh" in out.columns:
            khoa = (
                [col_country, col_iso3, "Year"]
                if col_country is not None
                else [col_iso3, "Year"]
            )
            out, _ = self._chuyen_sang_dang_rong(out, khoa=khoa)
        else:
            cot_nguon = self._lay_cot_nguon(out)
            if not cot_nguon:
                raise LoiThieuCot(
                    "Khong tim thay cot san luong dien hop le trong du lieu nam."
                )
            for c in cot_nguon:
                out[c] = pd.to_numeric(out[c], errors="coerce")

        if out.duplicated(subset=[col_iso3, "Year"]).any():
            raise LoiDinhDangDuLieu(
                "Phat hien ban ghi trung khoa (ISO 3 code, Year) trong du lieu nam."
            )
        return out.sort_values([col_iso3, "Year"]).reset_index(drop=True)

    # -----------------------------------------------------------------------
    # Ham 1: tong hop theo nam
    # -----------------------------------------------------------------------
    def tong_hop_theo_nam(
        self,
        df_monthly: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Cong san luong cac thang thanh san luong ca nam cho tung quoc gia.

        Tham so:
            df_monthly: Bang Ember Monthly sach; neu None dung self.df_monthly.

        Tra ve:
            DataFrame dang rong theo tung cap (ISO3, Year).

        Ngoai le:
            LoiDuLieuRong: Khi bang dau vao rong.
            LoiThieuCot: Khi thieu cot bat buoc.
            LoiDinhDangDuLieu: Khi ngay thang sai hoac trung khoa.
        """
        nguon = self.df_monthly if df_monthly is None else df_monthly
        df, col_country, col_iso3, cot_nguon = self._chuan_bi_df_thang(nguon)

        ket_qua = (
            df.groupby([col_country, col_iso3, "_year"], dropna=False)[cot_nguon]
            .sum(min_count=1)
            .reset_index()
            .rename(columns={"_year": "Year"})
        )
        if ket_qua.duplicated(subset=[col_iso3, "Year"]).any():
            raise LoiDinhDangDuLieu(
                "Ket qua tong hop theo nam bi trung khoa (ISO 3 code, Year)."
            )
        NHAT_KY.info(
            "Tong hop theo nam xong: %d dong vao -> %d dong ra.",
            len(df),
            len(ket_qua),
        )
        return ket_qua.sort_values([col_iso3, "Year"]).reset_index(drop=True)

    # -----------------------------------------------------------------------
    # Ham 2: tong hop theo mua
    # -----------------------------------------------------------------------
    def tong_hop_theo_mua(
        self,
        df_monthly: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Cong san luong theo mua, kem cot cho biet mua co du so thang khong.

        Tham so:
            df_monthly: Bang Ember Monthly sach; neu None dung self.df_monthly.

        Tra ve:
            DataFrame dang rong theo (ISO3, Year, Season) kem cot mua_day_du.

        Ngoai le:
            LoiDuLieuRong: Khi bang dau vao rong.
            LoiThieuCot: Khi thieu cot bat buoc.
            LoiDinhDangDuLieu: Khi thang chua co trong cau hinh mua hoac trung khoa.
        """
        if not self.quy_uoc_mua:
            raise LoiDinhDangDuLieu(
                "Quy uoc phan chia mua ('phan_tich.mua') chua duoc cau hinh."
            )

        nguon = self.df_monthly if df_monthly is None else df_monthly
        df, col_country, col_iso3, cot_nguon = self._chuan_bi_df_thang(nguon)

        thang_chua_dinh_nghia = sorted(set(df["_month"]) - set(self.quy_uoc_mua))
        if thang_chua_dinh_nghia:
            raise LoiDinhDangDuLieu(
                f"Co thang chua duoc dinh nghia trong cau hinh mua: "
                f"{thang_chua_dinh_nghia}."
            )

        df["Season"] = df["_month"].map(self.quy_uoc_mua)
        df["Year"] = df["_year"]

        nhom = df.groupby([col_country, col_iso3, "Year", "Season"], dropna=False)
        ket_qua = nhom[cot_nguon].sum(min_count=1)
        ket_qua["so_thang_co_du_lieu"] = nhom["_month"].nunique()
        ket_qua = ket_qua.reset_index()

        ket_qua["so_thang_ky_vong"] = ket_qua["Season"].map(self.so_thang_moi_mua)
        ket_qua["mua_day_du"] = (
            ket_qua["so_thang_co_du_lieu"] >= ket_qua["so_thang_ky_vong"]
        )

        if ket_qua.duplicated(subset=[col_iso3, "Year", "Season"]).any():
            raise LoiDinhDangDuLieu(
                "Ket qua tong hop theo mua bi trung khoa (ISO 3 code, Year, Season)."
            )
        NHAT_KY.info(
            "Tong hop theo mua xong: %d dong vao -> %d dong ra.",
            len(df),
            len(ket_qua),
        )
        return ket_qua.sort_values([col_iso3, "Year", "Season"]).reset_index(drop=True)

    # -----------------------------------------------------------------------
    # Ham 3: tinh ty trong cac nguon dien
    # -----------------------------------------------------------------------
    def _ten_chuan(self, ten_cot: str) -> str:
        """Dua ten cot ve ten nguon chuan, vd 'Onshore Wind Generation' -> 'wind'."""
        ten = str(ten_cot).strip().lower()
        for hau_to in (" generation", "_generation", "_twh"):
            ten = ten.removesuffix(hau_to)
        return self.chuan_hoa_nguon.get(ten, ten)

    def _tim_cot_nguon(
        self,
        df: pd.DataFrame,
        danh_sach_nguon: list[str],
    ) -> list[str]:
        """Tim cac cot san luong cua df thuoc danh sach nguon chi dinh."""
        can_tim = {str(n).strip().lower() for n in danh_sach_nguon}
        ket_qua: list[str] = []
        for col in df.columns:
            ten_thap = str(col).strip().lower()
            if ten_thap in self.cot_khong_phai_nguon or ten_thap.endswith("share"):
                continue
            if self._ten_chuan(col) in can_tim:
                ket_qua.append(col)
        return ket_qua

    def tinh_ty_trong(self, df: pd.DataFrame | None = None) -> pd.DataFrame:
        """Them cac cot san luong tai tao, hoa thach, tong noi dia va ty trong (%).

        Mau so 'Total Generation' gom du cac nguon phat noi dia theo cau_hinh.yaml
        (nguon_tai_tao + nguon_hoa_thach + nguon_hat_nhan), loai tru cac nguon
        trong phan_tich.nguon_khong_tinh_noi_dia. Giu NaN cho nguon/nhom bi thieu.

        Tham so:
            df: Bang dang rong hoac dang dai; neu None dung self.df_yearly.

        Tra ve:
            DataFrame moi co them Renewable/Fossil/Total Generation va cac cot Share.

        Ngoai le:
            LoiDuLieuRong: Khi bang dau vao rong.
            LoiThieuCot: Khi khong tim thay cot san luong nguon phat hop le.
        """
        base_df = self.df_yearly if df is None else df
        if base_df is None or base_df.empty:
            raise LoiDuLieuRong("DataFrame dau vao cho tinh ty trong dang rong.")

        if "source" in base_df.columns and "generation_twh" in base_df.columns:
            out = self._chuan_bi_df_nam(base_df)
        else:
            out = base_df.copy()

        cot_tai_tao = self._tim_cot_nguon(out, self.nguon_tai_tao)
        cot_hoa_thach = self._tim_cot_nguon(out, self.nguon_hoa_thach)
        nguon_cha_hoa_thach = [
            cha
            for cha, con in self.nguon_tong_hop_trung.items()
            if any(c in self.nguon_hoa_thach for c in con)
            and cha not in self.nguon_hoa_thach
        ]
        cot_fossil_gop = self._tim_cot_nguon(out, nguon_cha_hoa_thach)
        cot_hat_nhan = self._tim_cot_nguon(out, self.nguon_hat_nhan)

        if not cot_tai_tao and not cot_hoa_thach and not cot_fossil_gop:
            raise LoiThieuCot(
                "Khong tim thay cot san luong thanh phan thuoc nhom tai tao "
                "hoac hoa thach."
            )

        cot_can_ep = list(
            dict.fromkeys(cot_tai_tao + cot_hoa_thach + cot_fossil_gop + cot_hat_nhan)
        )
        out[cot_can_ep] = out[cot_can_ep].apply(pd.to_numeric, errors="coerce")

        fossil_tp = tinh_tong(out, cot_hoa_thach)
        if cot_fossil_gop:
            fossil_tong = fossil_tp.combine_first(tinh_tong(out, cot_fossil_gop))
        else:
            fossil_tong = fossil_tp

        tai_tao_tong = tinh_tong(out, cot_tai_tao)
        hat_nhan_tong = tinh_tong(out, cot_hat_nhan)

        # Mau so chung: tong phat dien noi dia (tai tao + hoa thach + hat nhan)
        tong = pd.DataFrame(
            {"re": tai_tao_tong, "fo": fossil_tong, "nu": hat_nhan_tong}
        ).sum(axis=1, min_count=1)

        out["Renewable Generation"] = tai_tao_tong
        out["Fossil Generation"] = fossil_tong
        out["Total Generation"] = tong

        out["Renewable Share"] = chia_phan_tram(out["Renewable Generation"], tong)
        out["Fossil Share"] = chia_phan_tram(out["Fossil Generation"], tong)

        for nguon in self.nguon_chinh:
            ten_ng = str(nguon).strip().lower()
            if ten_ng in nguon_cha_hoa_thach:
                continue
            cot = self._tim_cot_nguon(out, [ten_ng])
            if cot:
                out[f"{ten_ng.capitalize()} Share"] = chia_phan_tram(
                    tinh_tong(out, cot), tong
                )

        return out

    # -----------------------------------------------------------------------
    # Ham 4: ghep GDP cua World Bank
    # -----------------------------------------------------------------------
    @staticmethod
    def _them_khoa(
        df: pd.DataFrame,
        cot_iso: str,
        cot_nam: str,
        ten_nguon: str,
    ) -> pd.DataFrame:
        """Them hai cot khoa chuan hoa (_iso3, _nam) va kiem tra khong trung lap."""
        df["_iso3"] = df[cot_iso].astype("string").str.strip().str.upper()
        nam_so = pd.to_numeric(df[cot_nam], errors="coerce")
        if nam_so.isna().any():
            raise LoiDinhDangDuLieu(
                f"Cot nam trong du lieu {ten_nguon} co gia tri khong hop le."
            )
        df["_nam"] = nam_so.astype("Int64")
        if df.duplicated(subset=["_iso3", "_nam"]).any():
            raise LoiDinhDangDuLieu(
                f"Khoa (ISO3, nam) trong du lieu {ten_nguon} bi trung lap."
            )
        return df

    def hop_nhat_gdp(
        self,
        df_ember: pd.DataFrame | None = None,
        df_world_bank: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Left join du lieu Ember voi chi so GDP PPP (world_bank_api.chi_so) va gdp_tier.

        Tham so:
            df_ember: Bang Ember da tong hop/tinh ty trong; None dung self.df_yearly.
            df_world_bank: Bang World Bank sach; None dung self.df_world_bank.

        Tra ve:
            DataFrame da ghep cot chi so GDP theo cau_hinh.yaml va gdp_tier (neu co).

        Ngoai le:
            LoiDuLieuRong: Khi bang Ember hoac World Bank rong.
            LoiThieuCot: Khi thieu cot khoa ISO3, nam hoac GDP.
            LoiDinhDangDuLieu: Khi trung khoa hoac so ban ghi thay doi sau ghep.
        """
        ember = self.df_yearly if df_ember is None else df_ember
        wb = self.df_world_bank if df_world_bank is None else df_world_bank

        if ember is None or ember.empty:
            raise LoiDuLieuRong("DataFrame Ember dau vao rong.")
        if wb is None or wb.empty:
            raise LoiDuLieuRong("DataFrame World Bank dau vao rong.")

        ember, wb = ember.copy(), wb.copy()

        cot_iso_e = self._tim_cot(ember, ["ISO 3 code", "iso3"], "ISO3 cua Ember")
        cot_nam_e = self._tim_cot(ember, ["Year", "year"], "Year cua Ember")
        cot_iso_w = self._tim_cot(
            wb,
            ["countryiso3code", "ISO 3 code", "iso3", "Country Code"],
            "ISO3 cua World Bank",
        )
        cot_nam_w = self._tim_cot(wb, ["date", "Year", "year"], "nam cua World Bank")
        cot_gdp = self._tim_cot(
            wb,
            [self.chi_so_gdp, "value", "gdp_per_capita_ppp_2021"],
            "GDP binh quan dau nguoi PPP",
        )

        ember = self._them_khoa(ember, cot_iso_e, cot_nam_e, "Ember")
        wb = self._them_khoa(wb, cot_iso_w, cot_nam_w, "World Bank")
        wb[self.chi_so_gdp] = pd.to_numeric(wb[cot_gdp], errors="coerce")

        cot_ghep = ["_iso3", "_nam", self.chi_so_gdp]
        if "gdp_tier" in wb.columns:
            cot_ghep.append("gdp_tier")

        for cot_trung in (self.chi_so_gdp, "gdp_tier"):
            if cot_trung in ember.columns and cot_trung in cot_ghep:
                ember = ember.drop(columns=[cot_trung])

        ket_qua = ember.merge(
            wb[cot_ghep],
            on=["_iso3", "_nam"],
            how="left",
            validate="one_to_one",
        )
        if len(ket_qua) != len(ember):
            raise LoiDinhDangDuLieu(
                f"So ban ghi thay doi sau khi hop nhat ({len(ember)} -> {len(ket_qua)})."
            )

        so_thieu = int(ket_qua[self.chi_so_gdp].isna().sum())
        NHAT_KY.info(
            "Hop nhat GDP xong: vao=%d, khop=%d, thieu_gdp=%d.",
            len(ember),
            len(ember) - so_thieu,
            so_thieu,
        )
        return ket_qua.drop(columns=["_iso3", "_nam"]).reset_index(drop=True)

    # -----------------------------------------------------------------------
    # Ham 5-6: dem so thang va doi chieu Monthly (da gop nam) voi Yearly
    # -----------------------------------------------------------------------
    def dem_so_thang_theo_nam(
        self,
        df_monthly: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Dem so thang co du lieu cua tung nguon dien trong moi (ISO3, nam).

        Ham nay bo sung cho tong_hop_theo_nam() (khong thay doi ham do): bang tong
        hop theo nam khong cho biet moi nam co bao nhieu thang du lieu, nen khong
        the biet mot nam chi co 8 thang hay du 12 thang. So thang duoc dem rieng
        cho tung nguon (chi dem thang co gia tri, bo qua NaN).

        Tham so:
            df_monthly: Bang Ember Monthly sach; neu None dung self.df_monthly.

        Tra ve:
            DataFrame dang dai gom iso3, year, source, so_thang_co_du_lieu.

        Ngoai le:
            LoiDuLieuRong: Khi bang dau vao rong.
            LoiThieuCot: Khi thieu cot bat buoc.
            LoiDinhDangDuLieu: Khi ngay thang sai hoac trung khoa.
        """
        nguon = self.df_monthly if df_monthly is None else df_monthly
        df, _, col_iso3, cot_nguon = self._chuan_bi_df_thang(nguon)

        dem = (
            df.groupby([col_iso3, "_year"], dropna=False)[cot_nguon]
            .count()
            .reset_index()
        )
        dai = dem.melt(
            id_vars=[col_iso3, "_year"],
            value_vars=cot_nguon,
            var_name="_ten_cot",
            value_name="so_thang_co_du_lieu",
        )
        ket_qua = pd.DataFrame(
            {
                "iso3": dai[col_iso3].astype("string").str.strip().str.upper(),
                "year": dai["_year"].astype(int),
                "source": dai["_ten_cot"].map(self._ten_chuan).astype("string"),
                "so_thang_co_du_lieu": dai["so_thang_co_du_lieu"].astype(int),
            }
        )
        if ket_qua.duplicated(subset=COT_KHOA_DOI_CHIEU).any():
            raise LoiDinhDangDuLieu(
                "Dem so thang bi trung khoa (iso3, year, source)."
            )
        return ket_qua.sort_values(COT_KHOA_DOI_CHIEU).reset_index(drop=True)

    def _sang_dang_dai_theo_nguon(
        self,
        df: pd.DataFrame | None,
        ten_cot_gia_tri: str,
        mo_ta: str,
    ) -> tuple[pd.DataFrame, pd.DataFrame | None]:
        """Doi bang rong (moi nguon mot cot) sang dang dai (iso3, year, source).

        Tra ve (bang dai, bang iso3 -> country hoac None neu khong co ten nuoc).
        """
        if df is None or df.empty:
            raise LoiDuLieuRong(f"Bang {mo_ta} dau vao doi chieu dang rong.")

        col_iso3 = self._tim_cot(df, COT_ISO3_UNG_VIEN, f"ma ISO3 cua {mo_ta}")
        col_year = self._tim_cot(df, COT_NAM_UNG_VIEN, f"nam cua {mo_ta}")
        col_country = next(
            (c for c in COT_QUOC_GIA_UNG_VIEN if c in df.columns), None
        )
        cot_khoa = [c for c in (col_country, col_iso3, col_year) if c is not None]
        cot_nguon = self._lay_cot_nguon(df.drop(columns=cot_khoa))
        if not cot_nguon:
            raise LoiThieuCot(
                f"Khong tim thay cot san luong dien hop le trong bang {mo_ta}."
            )

        nam_so = pd.to_numeric(df[col_year], errors="coerce")
        if nam_so.isna().any():
            raise LoiDinhDangDuLieu(
                f"Cot '{col_year}' cua bang {mo_ta} chua gia tri nam khong hop le."
            )
        iso3 = df[col_iso3].astype("string").str.strip().str.upper()

        rong = df[cot_nguon].apply(pd.to_numeric, errors="coerce")
        rong["_iso3"] = iso3.to_numpy()
        rong["_nam"] = nam_so.astype(int).to_numpy()
        dai = rong.melt(
            id_vars=["_iso3", "_nam"],
            value_vars=cot_nguon,
            var_name="_ten_cot",
            value_name=ten_cot_gia_tri,
        )
        ket_qua = pd.DataFrame(
            {
                "iso3": dai["_iso3"].astype("string"),
                "year": dai["_nam"].astype(int),
                "source": dai["_ten_cot"].map(self._ten_chuan).astype("string"),
                ten_cot_gia_tri: dai[ten_cot_gia_tri].astype(float),
            }
        )
        if ket_qua.duplicated(subset=COT_KHOA_DOI_CHIEU).any():
            raise LoiDinhDangDuLieu(
                f"Bang {mo_ta} bi trung khoa (iso3, year, source) sau khi chuan hoa "
                "ten nguon."
            )

        bang_nuoc = None
        if col_country is not None:
            bang_nuoc = (
                pd.DataFrame(
                    {
                        "iso3": iso3.to_numpy(),
                        "country": df[col_country].astype("string").to_numpy(),
                    }
                )
                .dropna(subset=["iso3"])
                .drop_duplicates(subset="iso3")
            )
            bang_nuoc["iso3"] = bang_nuoc["iso3"].astype("string")
        return ket_qua, bang_nuoc

    def doi_chieu_monthly_yearly(
        self,
        df_monthly_nam: pd.DataFrame | None = None,
        df_yearly: pd.DataFrame | None = None,
        df_so_thang: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Doi chieu san luong Monthly (da gop nam) voi Yearly theo tung nguon dien.

        Tham so:
            df_monthly_nam: Ket qua tong_hop_theo_nam(); None thi tu goi ham do.
            df_yearly: Bang Ember Yearly (dang dai hoac rong); None dung
                self.df_yearly. Bang duoc chuan hoa bang _chuan_bi_df_nam().
            df_so_thang: Ket qua dem_so_thang_theo_nam(); None thi tu tinh tu
                self.df_monthly.

        Tra ve:
            DataFrame dang dai gom country (neu co), iso3, year, source,
            monthly_twh, yearly_twh, so_thang_monthly, day_du_12_thang. Cac cap
            chi co o mot trong hai nguon van duoc giu lai (gia tri phia kia la NaN).

        Ngoai le:
            LoiDuLieuRong: Khi mot trong cac bang dau vao rong.
            LoiThieuCot: Khi thieu cot khoa/cot san luong hoac bang dem thang.
            LoiDinhDangDuLieu: Khi nam khong hop le hoac trung khoa.
        """
        monthly_nam = (
            self.tong_hop_theo_nam() if df_monthly_nam is None else df_monthly_nam
        )
        yearly = self._chuan_bi_df_nam(
            self.df_yearly if df_yearly is None else df_yearly
        )
        so_thang = (
            self.dem_so_thang_theo_nam() if df_so_thang is None else df_so_thang
        )

        cot_thieu = (set(COT_KHOA_DOI_CHIEU) | {"so_thang_co_du_lieu"}) - set(
            so_thang.columns
        )
        if cot_thieu:
            raise LoiThieuCot(
                f"Bang dem so thang thieu cot: {', '.join(sorted(cot_thieu))}."
            )

        dai_m, nuoc_m = self._sang_dang_dai_theo_nguon(
            monthly_nam, "monthly_twh", "Monthly"
        )
        dai_y, nuoc_y = self._sang_dang_dai_theo_nguon(yearly, "yearly_twh", "Yearly")

        ket_qua = dai_m.merge(
            dai_y, on=COT_KHOA_DOI_CHIEU, how="outer", validate="one_to_one"
        )

        dem = so_thang[COT_KHOA_DOI_CHIEU + ["so_thang_co_du_lieu"]].copy()
        dem["iso3"] = dem["iso3"].astype("string")
        dem["source"] = dem["source"].astype("string")
        dem["year"] = dem["year"].astype(int)
        ket_qua = ket_qua.merge(
            dem, on=COT_KHOA_DOI_CHIEU, how="left", validate="one_to_one"
        )
        ket_qua["so_thang_monthly"] = (
            ket_qua.pop("so_thang_co_du_lieu").fillna(0).astype(int)
        )
        ket_qua["day_du_12_thang"] = ket_qua["so_thang_monthly"] >= SO_THANG_MOT_NAM

        bang_nuoc = [b for b in (nuoc_m, nuoc_y) if b is not None]
        if bang_nuoc:
            nuoc = pd.concat(bang_nuoc).drop_duplicates(subset="iso3")
            ket_qua = ket_qua.merge(nuoc, on="iso3", how="left", validate="many_to_one")
            ket_qua = ket_qua[
                ["country"] + [c for c in ket_qua.columns if c != "country"]
            ]

        ket_qua = ket_qua.sort_values(COT_KHOA_DOI_CHIEU).reset_index(drop=True)
        NHAT_KY.info(
            "Doi chieu Monthly-Yearly xong: %d dong, %d dong chua du 12 thang.",
            len(ket_qua),
            int((~ket_qua["day_du_12_thang"]).sum()),
        )


        ket_qua["trang_thai_monthly"] = np.select([ket_qua["so_thang_monthly"].eq(0),
                                                   ket_qua["so_thang_monthly"].between(1, 11),
                                                   ket_qua["so_thang_monthly"].eq(12),
                                                   ],
                                                   ["khong_co_du_lieu",
                                                    "du_lieu_chua_day_du",
                                                    "du_12_thang",
                                                    ],
                                                    default="khong_xac_dinh",)
        return ket_qua

    def tong_hop_theo_cot(
        self,
        df: pd.DataFrame,
        theo: list[str],
    ) -> pd.DataFrame:
        """Tong hop so lieu cua df theo danh sach cot nhom chi dinh.

        Tham so:
            df: Bang du lieu dau vao da lam sach hoac da tinh ty trong.
            theo: Danh sach ten cot dung de nhom.

        Tra ve:
            Bang moi gom moi nhom mot dong kem so ban ghi va thong ke mo ta.

        Ngoai le:
            LoiDuLieuRong: Khi bang dau vao rong.
            LoiDinhDangDuLieu: Khi danh sach `theo` rong hoac sai kieu.
            LoiThieuCot: Khi mot cot trong `theo` khong co trong df.
        """
        if df is None or df.empty:
            raise LoiDuLieuRong("Bang du lieu dau vao de tong hop bi rong.")
        if not isinstance(theo, list) or not theo:
            raise LoiDinhDangDuLieu("Tham so 'theo' phai la danh sach khong rong.")

        cot_nhom = [str(c) for c in theo]
        cot_thieu = [c for c in cot_nhom if c not in df.columns]
        if cot_thieu:
            raise LoiThieuCot(
                f"Thieu cot nhom trong bang du lieu: {', '.join(cot_thieu)}."
            )

        cot_so = [
            c
            for c in df.columns
            if c not in cot_nhom and pd.api.types.is_numeric_dtype(df[c])
        ]
        nhom = df.groupby(cot_nhom, dropna=False, sort=True)
        ket_qua = pd.DataFrame({"so_ban_ghi": nhom.size()})

        for col in cot_so:
            ten_thap = str(col).strip().lower()
            if ten_thap.endswith("share") or "gdp" in ten_thap:
                ket_qua[f"{col}_trung_binh"] = nhom[col].mean()
                ket_qua[f"{col}_trung_vi"] = nhom[col].median()
            else:
                ket_qua[col] = nhom[col].sum(min_count=1)

        if (
            "Renewable Generation" in ket_qua.columns
            and "Total Generation" in ket_qua.columns
        ):
            ket_qua["ty_trong_tai_tao_tong_pct"] = chia_phan_tram(
                ket_qua["Renewable Generation"],
                ket_qua["Total Generation"],
            )

        return ket_qua.reset_index()

    def tra_loi_cau_hoi(self, df: pd.DataFrame) -> dict[str, object]:
        """Tong hop cac chi so tra loi cau hoi nghien cuu tu bang du lieu Giai doan 2.

        Tham so:
            df: Bang du lieu cap quoc gia-nam da tinh ty trong (va gdp_tier neu co).

        Tra ve:
            Tu dien chua cac chi so xu huong theo nam va chenh lech theo nhom GDP.

        Ngoai le:
            LoiDuLieuRong: Khi bang dau vao rong.
            LoiThieuCot: Khi thieu cot bat buoc de tra loi cau hoi.
            LoiDinhDangDuLieu: Khi du lieu khong hop le hoac trung khoa.
        """
        if df is None or df.empty:
            raise LoiDuLieuRong("Bang du lieu dau vao de tra loi cau hoi bi rong.")

        pt_nam = PhanTichXuHuongNam(df_nam=df, cau_hinh=self.config)
        bang_nam = pt_nam.thong_ke_co_cau_theo_nam()
        tom_tat_nam = pt_nam.phan_tich_dich_chuyen_tai_tao_hoa_thach(bang_nam)

        ket_qua: dict[str, object] = {
            "so_quan_sat": int(len(df)),
            "nam_bat_dau": tom_tat_nam["nam_dau"],
            "nam_ket_thuc": tom_tat_nam["nam_cuoi"],
            "tai_tao_dau_ky_pct": tom_tat_nam["tai_tao_dau_pct"],
            "tai_tao_cuoi_ky_pct": tom_tat_nam["tai_tao_cuoi_pct"],
            "thay_doi_tai_tao_pp": tom_tat_nam["thay_doi_tai_tao_pp"],
            "hoa_thach_dau_ky_pct": tom_tat_nam["hoa_thach_dau_pct"],
            "hoa_thach_cuoi_ky_pct": tom_tat_nam["hoa_thach_cuoi_pct"],
            "thay_doi_hoa_thach_pp": tom_tat_nam["thay_doi_hoa_thach_pp"],
            "nam_tai_tao_vuot_hoa_thach": tom_tat_nam["nam_tai_tao_vuot_hoa_thach"],
        }

        if "gdp_tier" in df.columns and df["gdp_tier"].dropna().any():
            pt_gdp = PhanTichNhomGdp(df_gdp=df, cau_hinh=self.config)
            tom_tat_gdp = pt_gdp.phan_tich_bien_dong_chenh_lech()
            ket_qua["chenh_lech_gdp_trung_vi_pp"] = tom_tat_gdp.get(
                "trung_vi_chenh_lech_diem_pt"
            )
            ket_qua["chenh_lech_gdp_cuoi_ky_pp"] = tom_tat_gdp.get(
                "chenh_lech_nam_cuoi_diem_pt"
            )
        else:
            ket_qua["chenh_lech_gdp_trung_vi_pp"] = None
            ket_qua["chenh_lech_gdp_cuoi_ky_pp"] = None

        return ket_qua
    # -----------------------------------------------------------------------
    # Chay toan bo quy trinh
    # -----------------------------------------------------------------------
    def tong_hop(self, tu_du_lieu_thang: bool = True) -> pd.DataFrame:
        """Chay lan luot: tong hop/chuan bi theo nam -> tinh ty trong -> ghep GDP.

        Tham so:
            tu_du_lieu_thang: True de tong hop tu df_monthly len nam;
                False de dung truc tiep df_yearly (ho tro ca dang dai va dang rong).

        Tra ve:
            DataFrame df_merged da tinh ty trong va ghep GDP/gdp_tier.

        Ngoai le:
            LoiDuLieuRong: Khi du lieu dau vao rong.
            LoiThieuCot: Khi thieu cot bat buoc.
            LoiDinhDangDuLieu: Khi du lieu sai dinh dang hoac trung khoa.
        """
        if tu_du_lieu_thang:
            df_nam = self.tong_hop_theo_nam()
        else:
            df_nam = self._chuan_bi_df_nam(self.df_yearly)

        df_chi_tieu = self.tinh_ty_trong(df_nam)
        return self.hop_nhat_gdp(df_chi_tieu)


#-------------------------------------------------------------------
class PhanTichNhomGdp:
    """Phan tich ty trong dien tai tao va co cau nguon dien theo cac nhom GDP Q1-Q4.

    Su dung truc tiep cac chi so ty trong cap quoc gia theo tung nam da tinh o
    Giai doan 2, khong tinh lai ty trong cap quoc gia tu du lieu tho.

    Tham so:
        df_gdp: Bang du lieu cap quoc gia-nam da ghep GDP va gdp_tier tu Giai doan 2.
        cau_hinh: QuanLyCauHinh, dict, duong dan cau_hinh.yaml hoac None.

    Tra ve:
        Doi tuong PhanTichNhomGdp.

    Ngoai le:
        LoiDuLieuRong: Khi bang du lieu rong hoac het dong hop le sau loc.
        LoiThieuCot: Khi thieu cot bat buoc hoac thieu cot nam.
        LoiDinhDangDuLieu: Khi trung khoa (iso3, Year), cot toan thieu hoac sai cau hinh.
    """

    def __init__(
        self,
        df_gdp: pd.DataFrame,
        cau_hinh: QuanLyCauHinh | dict[str, Any] | str | Path | None = None,
    ) -> None:
        """Khoi tao bo phan tich theo nhom GDP va kiem tra du lieu dau vao.

        Tham so:
            df_gdp: Bang du lieu da hop nhat Ember va World Bank tu Giai doan 2.
            cau_hinh: QuanLyCauHinh, dict, duong dan YAML hoac None.

        Tra ve:
            Khong tra ve gia tri.

        Ngoai le:
            LoiDuLieuRong: Khi bang dau vao rong hoac khong con dong hop le.
            LoiThieuCot: Khi thieu cot bat buoc.
            LoiDinhDangDuLieu: Khi sai cau hinh, sai kieu hoac trung khoa (iso3, Year).
        """
        self._cau_hinh = self._doc_cau_hinh(cau_hinh)
        phan_tich = self._cau_hinh.get("phan_tich", {})
        if not isinstance(phan_tich, dict):
            raise LoiDinhDangDuLieu("Thieu muc 'phan_tich' hop le trong cau hinh.")

        self._nam_bat_dau, self._nam_ket_thuc = self._lay_khoang_nam(phan_tich)
        self._nhan_nhom_gdp = self._lay_nhan_nhom_gdp(phan_tich)
        self._cot_nguon_so_sanh = self._lay_cot_nguon_so_sanh(self._cau_hinh)
        self._lam_tron_bang = int(phan_tich.get("so_chu_so_thap_phan_bang", 6))
        self._lam_tron_tom_tat = int(phan_tich.get("so_chu_so_thap_phan_tom_tat", 2))
        self._encoding = str(
            self._cau_hinh.get("tham_so", {}).get("encoding", "utf-8")
        )
        self._thu_muc_ket_qua = self._lay_thu_muc_ket_qua(self._cau_hinh)
        self._bao_cao_du_lieu_thieu: dict[str, int] = {}
        self._du_lieu = self._chuan_bi_du_lieu(df_gdp)

    @staticmethod
    def _doc_cau_hinh(
        cau_hinh: QuanLyCauHinh | dict[str, Any] | str | Path | None,
    ) -> dict[str, Any]:
        """Doc tu dien cau hinh tu QuanLyCauHinh, dict hoac duong dan YAML."""
        if isinstance(cau_hinh, QuanLyCauHinh):
            return cau_hinh.du_lieu
        if isinstance(cau_hinh, dict):
            return cau_hinh
        if cau_hinh is None or isinstance(cau_hinh, (str, Path)):
            duong_dan = DUONG_DAN_CAU_HINH_MAC_DINH if cau_hinh is None else cau_hinh
            return tai_cau_hinh(duong_dan)
        raise LoiDinhDangDuLieu("cau_hinh phai la QuanLyCauHinh, dict, str hoac Path.")

    @staticmethod
    def _lay_khoang_nam(phan_tich: dict[str, Any]) -> tuple[int, int]:
        """Lay khoang nam phan tich [nam_bat_dau, nam_ket_thuc] tu cau hinh."""
        nam_dau = int(phan_tich.get("nam_bat_dau", 2000))
        nam_cuoi = int(phan_tich.get("nam_ket_thuc", 2025))
        if nam_dau > nam_cuoi:
            raise LoiDinhDangDuLieu(
                f"Khoang nam khong hop le: {nam_dau} > {nam_cuoi}."
            )
        return nam_dau, nam_cuoi

    @staticmethod
    def _lay_nhan_nhom_gdp(phan_tich: dict[str, Any]) -> list[str]:
        """Lay danh sach 4 nhan nhom GDP Q1-Q4 theo dung thu tu tu cau hinh."""
        nhom_gdp = phan_tich.get("nhom_gdp", {})
        nhan = (
            nhom_gdp.get("nhan", NHAN_NHOM_GDP_MAC_DINH)
            if isinstance(nhom_gdp, dict)
            else NHAN_NHOM_GDP_MAC_DINH
        )
        if not isinstance(nhan, list) or len(nhan) < 2:
            raise LoiDinhDangDuLieu(
                "Muc 'phan_tich.nhom_gdp.nhan' phai la danh sach it nhat 2 nhan."
            )
        return [str(ten).strip() for ten in nhan]

    @staticmethod
    def _lay_cot_nguon_so_sanh(cau_hinh: dict[str, Any]) -> list[str]:
        """Lay danh sach 4 cot ty trong nguon dien chinh tu muc bieu_do."""
        bieu_do = cau_hinh.get("bieu_do", {})
        cot = (
            bieu_do.get("cot_nguon_so_sanh", COT_NGUON_CHINH_MAC_DINH)
            if isinstance(bieu_do, dict)
            else COT_NGUON_CHINH_MAC_DINH
        )
        if not isinstance(cot, list) or not cot:
            return list(COT_NGUON_CHINH_MAC_DINH)
        return [str(ten).strip() for ten in cot]

    @staticmethod
    def _lay_thu_muc_ket_qua(cau_hinh: dict[str, Any]) -> Path:
        """Xac dinh thu muc xuat ket qua ket_qua/phan_tich_gdp tu cau hinh."""
        duong_dan = cau_hinh.get("duong_dan", {})
        if isinstance(duong_dan, dict) and duong_dan.get("phan_tich_gdp"):
            return Path(str(duong_dan["phan_tich_gdp"]))
        ket_qua = (
            str(duong_dan.get("ket_qua", "ket_qua"))
            if isinstance(duong_dan, dict)
            else "ket_qua"
        )
        return Path(ket_qua) / "phan_tich_gdp"

    @classmethod
    def tu_tep_cau_hinh(
        cls,
        df_gdp: pd.DataFrame,
        duong_dan: str | Path = DUONG_DAN_CAU_HINH_MAC_DINH,
    ) -> PhanTichNhomGdp:
        """Tao PhanTichNhomGdp tu duong dan tep cau_hinh.yaml.

        Tham so:
            df_gdp: Bang du lieu cap quoc gia-nam da ghep GDP tu Giai doan 2.
            duong_dan: Duong dan toi tep cau_hinh.yaml.

        Tra ve:
            Doi tuong PhanTichNhomGdp.

        Ngoai le:
            CauHinhError: Khi tep cau hinh khong ton tai hoac sai cau truc.
            LoiDuLieu: Khi du lieu dau vao khong hop le.
        """
        return cls(df_gdp=df_gdp, cau_hinh=QuanLyCauHinh(duong_dan))

    @property
    def du_lieu(self) -> pd.DataFrame:
        """Tra ve ban sao bang du lieu hop le dung cho phan tich nhom GDP.

        Tham so:
            Khong co tham so.

        Tra ve:
            Ban sao DataFrame da loc trong khoang nam va du gdp_tier/ty trong.

        Ngoai le:
            Khong phat ngoai le.
        """
        return self._du_lieu.copy()

    @property
    def khoang_nam(self) -> tuple[int, int]:
        """Tra ve khoang nam phan tich (nam_bat_dau, nam_ket_thuc).

        Tham so:
            Khong co tham so.

        Tra ve:
            Bo hai so nguyen (nam_bat_dau, nam_ket_thuc).

        Ngoai le:
            Khong phat ngoai le.
        """
        return (self._nam_bat_dau, self._nam_ket_thuc)

    @property
    def nhan_nhom_gdp(self) -> list[str]:
        """Tra ve ban sao danh sach nhan nhom GDP theo thu tu Q1 den Q4.

        Tham so:
            Khong co tham so.

        Tra ve:
            Danh sach ten nhom GDP tu thap den cao.

        Ngoai le:
            Khong phat ngoai le.
        """
        return list(self._nhan_nhom_gdp)

    @property
    def bao_cao_du_lieu_thieu(self) -> dict[str, int]:
        """Tra ve thong ke cac dong bi loai do thieu hoac bat thuong truoc phan tich.

        Tham so:
            Khong co tham so.

        Tra ve:
            Tu dien ghi so dong vao, so dong loai theo tung ly do va so dong hop le.

        Ngoai le:
            Khong phat ngoai le.
        """
        return dict(self._bao_cao_du_lieu_thieu)

    def __len__(self) -> int:
        """Tra ve so quan sat cap quoc gia-nam hop le trong bo phan tich.

        Tham so:
            Khong co tham so.

        Tra ve:
            So dong du lieu hop le.

        Ngoai le:
            Khong phat ngoai le.
        """
        return len(self._du_lieu)

    def __repr__(self) -> str:
        """Tra ve chuoi bieu dien ngan gon cua PhanTichNhomGdp.

        Tham so:
            Khong co tham so.

        Tra ve:
            Chuoi ghi so quan sat va khoang nam phan tich.

        Ngoai le:
            Khong phat ngoai le.
        """
        return (
            f"PhanTichNhomGdp(so_dong={len(self)}, "
            f"khoang_nam={self._nam_bat_dau}-{self._nam_ket_thuc})"
        )

    def __eq__(self, doi_tuong_khac: object) -> bool:
        """So sanh hai PhanTichNhomGdp theo khoang nam, nhan nhom va so dong.

        Tham so:
            doi_tuong_khac: Doi tuong can so sanh.

        Tra ve:
            True neu cung lop, cung cau hinh va cung du lieu phan tich.

        Ngoai le:
            Khong phat ngoai le.
        """
        if type(self) is not type(doi_tuong_khac):
            return False
        return (
            self._nam_bat_dau == doi_tuong_khac._nam_bat_dau
            and self._nam_ket_thuc == doi_tuong_khac._nam_ket_thuc
            and self._nhan_nhom_gdp == doi_tuong_khac._nhan_nhom_gdp
            and self._du_lieu.equals(doi_tuong_khac._du_lieu)
        )

    def _kiem_tra_cot_dau_vao(self, df_gdp: pd.DataFrame) -> tuple[pd.DataFrame, str]:
        """Kiem tra bang khong rong, du cot bat buoc va xac dinh cot nam."""
        if df_gdp is None or df_gdp.empty:
            raise LoiDuLieuRong("Bang du lieu dau vao cho phan tich GDP bi rong.")

        cot_nam = "Year" if "Year" in df_gdp.columns else (
            "year" if "year" in df_gdp.columns else ""
        )
        if not cot_nam:
            raise LoiThieuCot("Bang du lieu thieu cot nam ('Year' hoac 'year').")

        cot_can = list(dict.fromkeys(COT_BAT_BUOC_PHAN_TICH_GDP + self._cot_nguon_so_sanh))
        cot_thieu = [c for c in cot_can if c not in df_gdp.columns]
        if cot_thieu:
            raise LoiThieuCot(
                f"Bang phan tich GDP thieu cac cot bat buoc: {', '.join(cot_thieu)}."
            )
        return df_gdp.copy(), cot_nam

    def _loc_dong_hop_le(
        self,
        bang: pd.DataFrame,
        bc: dict[str, int],
    ) -> pd.DataFrame:
        """Thong ke va loai dong thieu gdp_tier, mau so <= 0 hoac ty trong bat thuong."""
        thieu_tier = bang["gdp_tier"].isna() | (
            ~bang["gdp_tier"].isin(self._nhan_nhom_gdp)
        )
        thieu_tai_tao = bang["Renewable Share"].isna()
        mau_so_khong_duong = bang["Total Generation"].isna() | (
            bang["Total Generation"] <= 0
        )
        ty_trong_bat_thuong = (bang["Renewable Share"] < 0) | (
            bang["Renewable Share"] > 100.0001
        )

        bc["so_dong_thieu_hoac_sai_gdp_tier"] = int(thieu_tier.sum())
        bc["so_dong_thieu_renewable_share"] = int(thieu_tai_tao.sum())
        bc["so_dong_mau_so_khong_duong"] = int(mau_so_khong_duong.sum())
        bc["so_dong_ty_trong_bat_thuong"] = int(ty_trong_bat_thuong.sum())

        loai = thieu_tier | thieu_tai_tao | mau_so_khong_duong | ty_trong_bat_thuong
        ket_qua = bang[~loai].copy()
        if ket_qua.empty:
            raise LoiDuLieuRong(
                "Khong con ban ghi hop le nao sau khi loc du lieu thieu va bat thuong."
            )
        return ket_qua

    def _chuan_bi_du_lieu(self, df_gdp: pd.DataFrame) -> pd.DataFrame:
        """Chuan hoa khoa, kiem tra trung, loc thieu/bat thuong va gioi han nam."""
        bang, cot_nam = self._kiem_tra_cot_dau_vao(df_gdp)
        bc: dict[str, int] = {"so_dong_vao": int(len(bang))}

        bang["iso3"] = bang["iso3"].where(
            bang["iso3"].isna(), bang["iso3"].astype(str).str.strip().str.upper()
        )
        bang["gdp_tier"] = bang["gdp_tier"].where(
            bang["gdp_tier"].isna(), bang["gdp_tier"].astype(str).str.strip()
        )
        bang.loc[bang["gdp_tier"] == "", "gdp_tier"] = pd.NA

        nam_so = pd.to_numeric(bang[cot_nam], errors="coerce")
        if nam_so.isna().all():
            raise LoiDinhDangDuLieu(f"Cot '{cot_nam}' khong chua gia tri nam hop le.")
        bang["Year"] = nam_so

        cot_so = list(
            dict.fromkeys(["Total Generation", "Renewable Share"] + self._cot_nguon_so_sanh)
        )
        for cot in cot_so:
            bang[cot] = pd.to_numeric(bang[cot], errors="coerce")

        if bang["gdp_tier"].isna().all():
            raise LoiDinhDangDuLieu("Cot 'gdp_tier' toan gia tri thieu.")
        if bang["Renewable Share"].isna().all():
            raise LoiDinhDangDuLieu("Cot 'Renewable Share' toan gia tri thieu.")

        # Loc trong giai doan nam cau hinh (2000-2025)
        hop_le_nam = bang["Year"].notna() & (bang["Year"] >= self._nam_bat_dau) & (
            bang["Year"] <= self._nam_ket_thuc
        )
        bc["so_dong_ngoai_khoang_nam"] = int((~hop_le_nam).sum())
        bang = bang[hop_le_nam].copy()
        bang["Year"] = bang["Year"].astype(int)

        if bang.duplicated(subset=["iso3", "Year"]).any():
            raise LoiDinhDangDuLieu(
                "Phat hien ban ghi trung khoa (iso3, Year) trong bang dau vao."
            )

        bang = self._loc_dong_hop_le(bang=bang, bc=bc)
        bc["so_dong_hop_le"] = int(len(bang))
        self._bao_cao_du_lieu_thieu = bc
        NHAT_KY.info(
            "Chuan bi phan tich nhom GDP xong: vao=%d, hop_le=%d, thieu_tier=%d.",
            bc["so_dong_vao"],
            bc["so_dong_hop_le"],
            bc["so_dong_thieu_hoac_sai_gdp_tier"],
        )
        return bang.sort_values(["Year", "iso3"]).reset_index(drop=True)

    def trung_vi_tai_tao_theo_nam(self) -> pd.DataFrame:
        """Tinh trung vi ty trong dien tai tao cua tung nhom GDP theo tung nam.

        Trung vi duoc tinh truc tiep tu cot Renewable Share cap quoc gia, khong
        tinh lai tu tong san luong cua ca nhom.

        Tham so:
            Khong co tham so.

        Tra ve:
            DataFrame gom: Year, gdp_tier, so_quoc_gia, trung_vi_tai_tao_pct,
            trung_binh_tai_tao_pct, q25_tai_tao_pct, q75_tai_tao_pct.

        Ngoai le:
            Khong phat ngoai le.
        """
        nhom = self._du_lieu.groupby(["Year", "gdp_tier"], sort=True)["Renewable Share"]
        bang = nhom.agg(
            so_quoc_gia="count",
            trung_vi_tai_tao_pct="median",
            trung_binh_tai_tao_pct="mean",
            q25_tai_tao_pct=lambda s: float(s.quantile(0.25)),
            q75_tai_tao_pct=lambda s: float(s.quantile(0.75)),
        ).reset_index()

        thu_tu_nhom = {ten: i for i, ten in enumerate(self._nhan_nhom_gdp)}
        bang["_thu_tu"] = bang["gdp_tier"].map(thu_tu_nhom)
        bang = (
            bang.sort_values(["Year", "_thu_tu"])
            .drop(columns=["_thu_tu"])
            .reset_index(drop=True)
        )
        cot_lam_tron = [
            "trung_vi_tai_tao_pct",
            "trung_binh_tai_tao_pct",
            "q25_tai_tao_pct",
            "q75_tai_tao_pct",
        ]
        bang[cot_lam_tron] = bang[cot_lam_tron].round(self._lam_tron_bang)
        return bang

    def chenh_lech_q4_q1_theo_nam(self) -> pd.DataFrame:
        """Tinh chenh lech trung vi ty trong tai tao Q4 - Q1 (diem phan tram) theo nam.

        Dong thoi tinh chenh lech giua nhom cao nhat va thap nhat hien co trong
        truong hop tap du lieu khong co quoc gia nao thuoc Q1_thap.

        Tham so:
            Khong co tham so.

        Tra ve:
            DataFrame theo tung nam voi trung vi tung nhom Q1-Q4,
            chenh_lech_q4_q1_diem_pt, thay_doi_q4_q1_yoy_diem_pt va chenh lech
            giua hai nhom cao-thap hien co.

        Ngoai le:
            Khong phat ngoai le.
        """
        trung_vi = self.trung_vi_tai_tao_theo_nam()
        xoay = trung_vi.pivot(
            index="Year", columns="gdp_tier", values="trung_vi_tai_tao_pct"
        )
        xoay = xoay.reindex(columns=self._nhan_nhom_gdp).reset_index()
        xoay.columns.name = None

        nhom_q1 = self._nhan_nhom_gdp[0]
        nhom_q4 = self._nhan_nhom_gdp[-1]
        xoay["chenh_lech_q4_q1_diem_pt"] = xoay[nhom_q4] - xoay[nhom_q1]
        xoay["thay_doi_q4_q1_yoy_diem_pt"] = xoay["chenh_lech_q4_q1_diem_pt"].diff()

        # Bo sung so sanh nhom cao nhat va thap nhat co du lieu (huu ich khi thieu Q1)
        nhom_co_du_lieu = [
            ten for ten in self._nhan_nhom_gdp if xoay[ten].notna().any()
        ]
        nhom_thap_hien_co = nhom_co_du_lieu[0]
        nhom_cao_hien_co = nhom_co_du_lieu[-1]
        xoay["nhom_thap_hien_co"] = nhom_thap_hien_co
        xoay["nhom_cao_hien_co"] = nhom_cao_hien_co
        xoay["chenh_lech_cao_thap_hien_co_diem_pt"] = (
            xoay[nhom_cao_hien_co] - xoay[nhom_thap_hien_co]
        )

        cot_so = self._nhan_nhom_gdp + [
            "chenh_lech_q4_q1_diem_pt",
            "thay_doi_q4_q1_yoy_diem_pt",
            "chenh_lech_cao_thap_hien_co_diem_pt",
        ]
        xoay[cot_so] = xoay[cot_so].round(self._lam_tron_bang)
        return xoay.sort_values("Year").reset_index(drop=True)

    def phan_tich_bien_dong_chenh_lech(self) -> dict[str, Any]:
        """Phan tich xu huong bien dong chenh lech ty trong tai tao qua thoi gian.

        Tham so:
            Khong co tham so.

        Tra ve:
            Tu dien tom tat chenh lech Q4-Q1 (va cao-thap hien co): trung vi,
            trung binh, nam cao nhat/thap nhat va bien dong dau ky - cuoi ky.

        Ngoai le:
            Khong phat ngoai le.
        """
        bang = self.chenh_lech_q4_q1_theo_nam()
        nhom_thieu = [
            ten for ten in self._nhan_nhom_gdp if not bang[ten].notna().any()
        ]
        q4_q1 = bang.dropna(subset=["chenh_lech_q4_q1_diem_pt"])
        co_du_q4_q1 = not q4_q1.empty

        cot_chinh = (
            "chenh_lech_q4_q1_diem_pt"
            if co_du_q4_q1
            else "chenh_lech_cao_thap_hien_co_diem_pt"
        )
        hop_le = bang.dropna(subset=[cot_chinh])
        if hop_le.empty:
            return {
                "co_du_q4_va_q1": False,
                "nhom_khong_co_du_lieu": nhom_thieu,
                "so_nam_so_sanh": 0,
            }

        dong_dau = hop_le.iloc[0]
        dong_cuoi = hop_le.iloc[-1]
        dong_max = hop_le.loc[hop_le[cot_chinh].idxmax()]
        dong_min = hop_le.loc[hop_le[cot_chinh].idxmin()]
        n = self._lam_tron_tom_tat

        ket_qua: dict[str, Any] = {
            "co_du_q4_va_q1": co_du_q4_q1,
            "nhom_khong_co_du_lieu": nhom_thieu,
            "cap_so_sanh_chinh": (
                f"{self._nhan_nhom_gdp[-1]} - {self._nhan_nhom_gdp[0]}"
                if co_du_q4_q1
                else f"{dong_dau['nhom_cao_hien_co']} - {dong_dau['nhom_thap_hien_co']}"
            ),
            "so_nam_so_sanh": int(len(hop_le)),
            "nam_dau_so_sanh": int(dong_dau["Year"]),
            "nam_cuoi_so_sanh": int(dong_cuoi["Year"]),
            "chenh_lech_nam_dau_diem_pt": round(float(dong_dau[cot_chinh]), n),
            "chenh_lech_nam_cuoi_diem_pt": round(float(dong_cuoi[cot_chinh]), n),
            "thay_doi_dau_den_cuoi_diem_pt": round(
                float(dong_cuoi[cot_chinh] - dong_dau[cot_chinh]), n
            ),
            "trung_vi_chenh_lech_diem_pt": round(float(hop_le[cot_chinh].median()), n),
            "trung_binh_chenh_lech_diem_pt": round(float(hop_le[cot_chinh].mean()), n),
            "nam_chenh_lech_cao_nhat": int(dong_max["Year"]),
            "chenh_lech_cao_nhat_diem_pt": round(float(dong_max[cot_chinh]), n),
            "nam_chenh_lech_thap_nhat": int(dong_min["Year"]),
            "chenh_lech_thap_nhat_diem_pt": round(float(dong_min[cot_chinh]), n),
        }
        return ket_qua

    def so_sanh_co_cau_nguon_theo_nhom(
        self,
        theo_nam: bool = False,
    ) -> pd.DataFrame:
        """So sanh co cau 4 nguon chinh (Hydro, Wind, Solar, Fossil) giua cac nhom GDP.

        Dong thoi tinh tong 4 nguon chinh va phan nguon con lai (vi du nuclear,
        bioenergy, other_renewables) de giai thich vi sao tong khong bang 100%.

        Tham so:
            theo_nam: Neu True tinh theo tung cap (Year, gdp_tier); False tinh ca giai doan.

        Tra ve:
            DataFrame gom trung vi (va trung binh) ty trong 4 nguon chinh,
            Renewable Share, tong 4 nguon chinh va phan nguon con lai (%).

        Ngoai le:
            Khong phat ngoai le.
        """
        khoa_nhom = ["Year", "gdp_tier"] if theo_nam else ["gdp_tier"]
        cot_can_tinh = list(dict.fromkeys(self._cot_nguon_so_sanh + ["Renewable Share"]))

        cac_cot_tong_hop: dict[str, tuple[str, Any]] = {
            "so_quan_sat": ("iso3", "count"),
            "so_quoc_gia": ("iso3", "nunique"),
        }
        for cot in cot_can_tinh:
            ten_ngan = cot.lower().replace(" share", "").replace(" ", "_")
            cac_cot_tong_hop[f"{ten_ngan}_trung_vi_pct"] = (cot, "median")
            cac_cot_tong_hop[f"{ten_ngan}_trung_binh_pct"] = (cot, "mean")

        bang = self._du_lieu.groupby(khoa_nhom, sort=True).agg(**cac_cot_tong_hop)
        bang = bang.reset_index()

        # Tinh tong 4 nguon chinh theo trung binh tung dong de kiem tra phan con lai
        du_lieu_tam = self._du_lieu[khoa_nhom + self._cot_nguon_so_sanh].copy()
        du_lieu_tam["_tong_4_nguon"] = du_lieu_tam[self._cot_nguon_so_sanh].sum(
            axis=1, min_count=1
        )
        du_lieu_tam["_phan_con_lai"] = 100.0 - du_lieu_tam["_tong_4_nguon"]
        phu = (
            du_lieu_tam.groupby(khoa_nhom, sort=True)[["_tong_4_nguon", "_phan_con_lai"]]
            .median()
            .reset_index()
            .rename(
                columns={
                    "_tong_4_nguon": "tong_4_nguon_chinh_trung_vi_pct",
                    "_phan_con_lai": "phan_nguon_con_lai_trung_vi_pct",
                }
            )
        )
        bang = bang.merge(phu, on=khoa_nhom, how="left")

        thu_tu_nhom = {ten: i for i, ten in enumerate(self._nhan_nhom_gdp)}
        bang["_thu_tu"] = bang["gdp_tier"].map(thu_tu_nhom)
        cot_sap_xep = ["Year", "_thu_tu"] if theo_nam else ["_thu_tu"]
        bang = bang.sort_values(cot_sap_xep).drop(columns=["_thu_tu"]).reset_index(drop=True)

        cot_so = [
            c for c in bang.columns if c.endswith("_pct")
        ]
        bang[cot_so] = bang[cot_so].round(self._lam_tron_bang)
        return bang

    def tom_tat_ket_qua(self) -> dict[str, Any]:
        """Tong hop cac so lieu chinh cua phan tich theo nhom GDP thanh dict JSON.

        Tham so:
            Khong co tham so.

        Tra ve:
            Tu dien chua pham vi nam, bao cao du lieu thieu, trung vi toan giai
            doan theo nhom GDP va bien dong chenh lech Q4-Q1.

        Ngoai le:
            Khong phat ngoai le.
        """
        co_cau = self.so_sanh_co_cau_nguon_theo_nhom(theo_nam=False)
        n = self._lam_tron_tom_tat
        trung_vi_toan_ky: dict[str, float] = {}
        for _, dong in co_cau.iterrows():
            trung_vi_toan_ky[str(dong["gdp_tier"])] = round(
                float(dong["renewable_trung_vi_pct"]), n
            )

        return {
            "pham_vi_nam": [self._nam_bat_dau, self._nam_ket_thuc],
            "so_quan_sat_hop_le": int(len(self._du_lieu)),
            "so_quoc_gia_duy_nhat": int(self._du_lieu["iso3"].nunique()),
            "bao_cao_du_lieu_thieu": self.bao_cao_du_lieu_thieu,
            "trung_vi_tai_tao_toan_ky_theo_nhom_pct": trung_vi_toan_ky,
            "bien_dong_chenh_lech": self.phan_tich_bien_dong_chenh_lech(),
        }

    def luu_ket_qua_bang(
        self,
        thu_muc_ra: str | Path | None = None,
    ) -> dict[str, Path]:
        """Xuat cac bang thong ke CSV va tep tom tat JSON vao ket_qua/phan_tich_gdp/.

        Tham so:
            thu_muc_ra: Thu muc dich; neu None se dung ket_qua/phan_tich_gdp/.

        Tra ve:
            Tu dien anh xa ten ket qua sang doi tuong Path vua ghi.

        Ngoai le:
            Khong phat ngoai le.
        """
        dich = self._thu_muc_ket_qua if thu_muc_ra is None else Path(thu_muc_ra)
        dich.mkdir(parents=True, exist_ok=True)

        cac_bang = {
            "trung_vi_tai_tao_theo_nam": (
                "trung_vi_tai_tao_theo_nhom_gdp_nam.csv",
                self.trung_vi_tai_tao_theo_nam(),
            ),
            "chenh_lech_q4_q1": (
                "chenh_lech_tai_tao_q4_q1_theo_nam.csv",
                self.chenh_lech_q4_q1_theo_nam(),
            ),
            "co_cau_nguon_theo_nhom": (
                "co_cau_nguon_dien_theo_nhom_gdp.csv",
                self.so_sanh_co_cau_nguon_theo_nhom(theo_nam=False),
            ),
            "co_cau_nguon_theo_nhom_nam": (
                "co_cau_nguon_dien_theo_nhom_gdp_nam.csv",
                self.so_sanh_co_cau_nguon_theo_nhom(theo_nam=True),
            ),
        }

        ket_qua_luu: dict[str, Path] = {}
        for khoa, (ten_tep, df_xuat) in cac_bang.items():
            duong_dan = dich / ten_tep
            df_xuat.to_csv(duong_dan, index=False, encoding=self._encoding)
            ket_qua_luu[khoa] = duong_dan

        tep_tom_tat = dich / "tom_tat_phan_tich_gdp.json"
        tep_tom_tat.write_text(
            json.dumps(self.tom_tat_ket_qua(), ensure_ascii=False, indent=2),
            encoding=self._encoding,
        )
        ket_qua_luu["tom_tat_json"] = tep_tom_tat

        NHAT_KY.info("Da luu %d tep ket qua phan tich GDP tai '%s'.", len(ket_qua_luu), dich)
        return ket_qua_luu


def phan_tich_nhom_gdp(
    df_gdp: pd.DataFrame,
    cau_hinh: QuanLyCauHinh | dict[str, Any] | str | Path | None = None,
) -> dict[str, Any]:
    """Ham vo mong chay toan bo phan tich co cau nguon dien theo nhom GDP Q1-Q4.

    Tham so:
        df_gdp: Bang du lieu cap quoc gia-nam da ghep GDP tu Giai doan 2.
        cau_hinh: QuanLyCauHinh, dict, duong dan cau_hinh.yaml hoac None.

    Tra ve:
        Tu dien chua cac bang ket qua va tom tat so lieu (khong ghi tep).

    Ngoai le:
        LoiDuLieuRong: Khi du lieu rong hoac het ban ghi hop le.
        LoiThieuCot: Khi thieu cot bat buoc.
        LoiDinhDangDuLieu: Khi du lieu hoac cau hinh sai dinh dang.
    """
    bo_phan_tich = PhanTichNhomGdp(df_gdp=df_gdp, cau_hinh=cau_hinh)
    return {
        "trung_vi_tai_tao_theo_nam": bo_phan_tich.trung_vi_tai_tao_theo_nam(),
        "chenh_lech_q4_q1": bo_phan_tich.chenh_lech_q4_q1_theo_nam(),
        "co_cau_nguon_theo_nhom": bo_phan_tich.so_sanh_co_cau_nguon_theo_nhom(
            theo_nam=False
        ),
        "co_cau_nguon_theo_nhom_nam": bo_phan_tich.so_sanh_co_cau_nguon_theo_nhom(
            theo_nam=True
        ),
        "tom_tat": bo_phan_tich.tom_tat_ket_qua(),
    }


#-------------------------------------------------------------------
def _doc_cau_hinh(
    config: QuanLyCauHinh | dict[str, Any] | str | Path | None,
) -> dict[str, Any]:
    """Chuan hoa dau vao cau hinh ve tu dien tham so."""
    if isinstance(config, QuanLyCauHinh):
        return config.du_lieu
    if isinstance(config, dict):
        return config
    if config is None or isinstance(config, (str, Path)):
        return QuanLyCauHinh(config or DUONG_DAN_CAU_HINH_MAC_DINH).du_lieu
    raise LoiDinhDangDuLieu("config phai la QuanLyCauHinh, dict, str, Path hoac None.")


def _lay_muc(du_lieu: dict[str, Any], khoa: str) -> dict[str, Any]:
    """Lay mot muc bat buoc dang tu dien tu cau hinh YAML."""
    muc = du_lieu.get(khoa)
    if not isinstance(muc, dict):
        raise LoiDinhDangDuLieu(f"Thieu muc '{khoa}' hop le trong cau hinh.")
    return muc


def _doc_chuoi(muc: dict[str, Any], khoa: str, nhan: str) -> str:
    """Doc chuoi khong rong tu cau hinh YAML."""
    val = muc.get(khoa)
    if not isinstance(val, str) or not val.strip():
        raise LoiDinhDangDuLieu(f"Thieu gia tri chuoi '{nhan}' trong cau hinh.")
    return val.strip()


def _doc_ds_chuoi(muc: dict[str, Any], khoa: str, nhan: str) -> list[str]:
    """Doc danh sach chuoi khong rong tu cau hinh YAML."""
    ds = muc.get(khoa)
    if not isinstance(ds, list) or not ds:
        raise LoiDinhDangDuLieu(f"Thieu danh sach '{nhan}' trong cau hinh.")
    kq = [str(item).strip() for item in ds]
    if any(not item for item in kq):
        raise LoiDinhDangDuLieu(f"Danh sach '{nhan}' chua phan tu rong.")
    return kq


def _kiem_tra_so_nguyen(gia_tri: Any, nhan: str, toi_thieu: int | None = None) -> int:
    """Kiem tra gia tri la so nguyen hop le (khong phai bool)."""
    if isinstance(gia_tri, bool) or not isinstance(gia_tri, int):
        raise LoiDinhDangDuLieu(f"Gia tri '{nhan}' phai la so nguyen.")
    if toi_thieu is not None and gia_tri < toi_thieu:
        raise LoiDinhDangDuLieu(f"Gia tri '{nhan}' phai >= {toi_thieu}.")
    return gia_tri


class PhanTichTheoMua:
    """Phan tich co cau nguon phat dien va ty trong tai tao theo mua.

    Lop chua doi tuong TongHopDienGdp (Giai doan 2) de dung dung chi so san luong
    va ty trong tu Ember Monthly; toan bo tham so duoc doc tu cau_hinh.yaml.

    Tham so:
        bo_tong_hop: Doi tuong TongHopDienGdp cua Giai doan 2; neu None tu tao.
        config: QuanLyCauHinh, dict, duong dan cau_hinh.yaml hoac None.

    Tra ve:
        Doi tuong PhanTichTheoMua.

    Ngoai le:
        LoiDinhDangDuLieu: Khi cau hinh thieu tham so bat buoc hoac sai kieu.
        CauHinhError: Khi tep cau hinh khong ton tai hoac sai cu phap YAML.
    """

    def __init__(
        self,
        bo_tong_hop: TongHopDienGdp | None = None,
        config: QuanLyCauHinh | dict[str, Any] | str | Path | None = None,
    ) -> None:
        """Khoi tao bo phan tich theo mua tu cau_hinh.yaml va TongHopDienGdp.

        Tham so:
            bo_tong_hop: Doi tuong TongHopDienGdp; neu None tu tao.
            config: QuanLyCauHinh, dict, duong dan cau_hinh.yaml hoac None.

        Tra ve:
            Khong tra ve gia tri.

        Ngoai le:
            LoiDinhDangDuLieu: Khi cau hinh sai kieu hoac thieu khoa bat buoc.
            CauHinhError: Khi tep cau hinh khong hop le.
        """
        if bo_tong_hop is not None and not isinstance(bo_tong_hop, TongHopDienGdp):
            raise LoiDinhDangDuLieu(
                "bo_tong_hop phai la doi tuong TongHopDienGdp hoac None."
            )

        if config is None and bo_tong_hop is not None:
            self._bo_tong_hop = bo_tong_hop
            self.config: dict[str, Any] = bo_tong_hop.config
        else:
            self.config = _doc_cau_hinh(config)
            self._bo_tong_hop = (
                bo_tong_hop
                if bo_tong_hop is not None
                else TongHopDienGdp(config=self.config)
            )

        cfg = _lay_muc(self.config, "phan_tich")
        duong_dan_cfg = _lay_muc(self.config, "duong_dan")
        tep_cfg = _lay_muc(self.config, "tep_du_lieu")
        cot_cfg = _lay_muc(self.config, "cot")
        tham_so_cfg = _lay_muc(self.config, "tham_so")

        self._encoding = _doc_chuoi(tham_so_cfg, "encoding", "tham_so.encoding")
        self._thu_muc_mac_dinh = Path(
            _doc_chuoi(duong_dan_cfg, "phan_tich_mua", "duong_dan.phan_tich_mua")
        )
        self._ten_tep = {
            "co_cau": _doc_chuoi(tep_cfg, "bang_co_cau_mua", "tep_du_lieu.bang_co_cau_mua"),
            "xu_huong": _doc_chuoi(
                tep_cfg, "bang_xu_huong_mua_nam", "tep_du_lieu.bang_xu_huong_mua_nam"
            ),
            "tom_tat": _doc_chuoi(
                tep_cfg, "tom_tat_phan_tich_mua", "tep_du_lieu.tom_tat_phan_tich_mua"
            )
        }

        self._nam_dau = _kiem_tra_so_nguyen(
            cfg.get("nam_bat_dau_theo_thang"), "phan_tich.nam_bat_dau_theo_thang"
        )
        self._nam_cuoi = _kiem_tra_so_nguyen(
            cfg.get("nam_ket_thuc"), "phan_tich.nam_ket_thuc"
        )
        if self._nam_dau > self._nam_cuoi:
            raise LoiDinhDangDuLieu(
                "phan_tich.nam_bat_dau_theo_thang phai <= phan_tich.nam_ket_thuc."
            )

        chi_mua_du = cfg.get("chi_mua_day_du")
        if not isinstance(chi_mua_du, bool):
            raise LoiDinhDangDuLieu("Gia tri 'phan_tich.chi_mua_day_du' phai la bool.")
        self._chi_mua_day_du = chi_mua_du

        self._lam_tron_bang = _kiem_tra_so_nguyen(
            cfg.get("so_chu_so_thap_phan_bang"),
            "phan_tich.so_chu_so_thap_phan_bang",
            toi_thieu=0,
        )
        self._lam_tron_tom_tat = _kiem_tra_so_nguyen(
            cfg.get("so_chu_so_thap_phan_tom_tat"),
            "phan_tich.so_chu_so_thap_phan_tom_tat",
            toi_thieu=0,
        )

        self._quy_uoc_mua: dict[int, str] = dict(self._bo_tong_hop.quy_uoc_mua)
        thu_tu_raw = _doc_ds_chuoi(cfg, "thu_tu_mua", "phan_tich.thu_tu_mua")
        if set(thu_tu_raw) != set(self._quy_uoc_mua.values()):
            raise LoiDinhDangDuLieu(
                "Danh sach 'phan_tich.thu_tu_mua' khong khop 'phan_tich.mua'."
            )
        self._thu_tu_mua = thu_tu_raw
        self._nguon_chinh = list(self._bo_tong_hop.nguon_chinh)

        self._ung_vien_iso3 = _doc_ds_chuoi(cot_cfg, "ung_vien_iso3", "cot.ung_vien_iso3")
        self._ung_vien_ngay = _doc_ds_chuoi(cot_cfg, "ung_vien_ngay", "cot.ung_vien_ngay")
        self._ung_vien_nam = _doc_ds_chuoi(cot_cfg, "ung_vien_nam", "cot.ung_vien_nam")
        self._ung_vien_mua = _doc_ds_chuoi(cot_cfg, "ung_vien_mua", "cot.ung_vien_mua")
        self._cot_nguon_dai = _doc_chuoi(cot_cfg, "nguon_dang_dai", "cot.nguon_dang_dai")
        self._cot_san_luong_dai = _doc_chuoi(
            cot_cfg, "san_luong_dang_dai", "cot.san_luong_dang_dai"
        )
        self._cot_mua_day_du = _doc_chuoi(cot_cfg, "co_mua_day_du", "cot.co_mua_day_du")
        self._cot_chi_so_gd2 = _doc_ds_chuoi(
            cot_cfg, "chi_so_giai_doan_2", "cot.chi_so_giai_doan_2"
        )

    @classmethod
    def tu_tep_cau_hinh(
        cls,
        duong_dan: str | Path = DUONG_DAN_CAU_HINH_MAC_DINH,
    ) -> PhanTichTheoMua:
        """Khoi tao PhanTichTheoMua truc tiep tu tep cau_hinh.yaml.

        Tham so:
            duong_dan: Duong dan tuong doi toi tep cau_hinh.yaml.

        Tra ve:
            Doi tuong PhanTichTheoMua.

        Ngoai le:
            CauHinhError: Khi tep cau hinh khong ton tai hoac sai cu phap.
            LoiDinhDangDuLieu: Khi cau hinh thieu tham so bat buoc.
        """
        ql = QuanLyCauHinh(duong_dan)
        return cls(bo_tong_hop=TongHopDienGdp(config=ql), config=ql)

    @property
    def khoang_nam(self) -> tuple[int, int]:
        """Tra ve khoang nam phan tich theo thang (nam_dau, nam_cuoi).

        Tham so:
            Khong co tham so.

        Tra ve:
            Bo hai so nguyen (nam_dau, nam_cuoi).

        Ngoai le:
            Khong phat ngoai le.
        """
        return (self._nam_dau, self._nam_cuoi)

    @property
    def thu_tu_mua(self) -> list[str]:
        """Tra ve danh sach cac mua theo thu tu chuan tu cau_hinh.yaml.

        Tham so:
            Khong co tham so.

        Tra ve:
            Danh sach ten mua.

        Ngoai le:
            Khong phat ngoai le.
        """
        return list(self._thu_tu_mua)

    @property
    def quy_uoc_mua_mo_ta(self) -> dict[str, list[int]]:
        """Tra ve ban do moi mua gom nhung thang nao theo cau_hinh.yaml.

        Tham so:
            Khong co tham so.

        Tra ve:
            Tu dien dang {ten_mua: [cac_thang]}.

        Ngoai le:
            Khong phat ngoai le.
        """
        ket_qua: dict[str, list[int]] = {}
        for mua in self._thu_tu_mua:
            ds_thang = sorted(
                t for t, ten_mua in self._quy_uoc_mua.items() if ten_mua == mua
            )
            if 12 in ds_thang and 1 in ds_thang:
                ds_thang = [t for t in ds_thang if t >= 10] + [
                    t for t in ds_thang if t < 10
                ]
            ket_qua[mua] = ds_thang
        return ket_qua

    @property
    def bo_tong_hop(self) -> TongHopDienGdp:
        """Tra ve doi tuong TongHopDienGdp duoc chua ben trong.

        Tham so:
            Khong co tham so.

        Tra ve:
            Doi tuong TongHopDienGdp cua Giai doan 2.

        Ngoai le:
            Khong phat ngoai le.
        """
        return self._bo_tong_hop

    def __repr__(self) -> str:
        """Tra ve chuoi mo ta ngan gon PhanTichTheoMua.

        Tham so:
            Khong co tham so.

        Tra ve:
            Chuoi ghi khoang nam va danh sach mua.

        Ngoai le:
            Khong phat ngoai le.
        """
        return (
            f"PhanTichTheoMua(nam={self._nam_dau}-{self._nam_cuoi}, "
            f"mua={self._thu_tu_mua})"
        )

    def __eq__(self, doi_tuong_khac: object) -> bool:
        """So sanh hai PhanTichTheoMua theo cau hinh phan tich mua.

        Tham so:
            doi_tuong_khac: Doi tuong can so sanh.

        Tra ve:
            True neu cung lop va cung tham so phan tich mua.

        Ngoai le:
            Khong phat ngoai le.
        """
        if type(self) is not type(doi_tuong_khac):
            return False
        return (
            self._nam_dau == doi_tuong_khac._nam_dau
            and self._nam_cuoi == doi_tuong_khac._nam_cuoi
            and self._quy_uoc_mua == doi_tuong_khac._quy_uoc_mua
            and self._thu_tu_mua == doi_tuong_khac._thu_tu_mua
            and self._chi_mua_day_du == doi_tuong_khac._chi_mua_day_du
            and self._bo_tong_hop == doi_tuong_khac._bo_tong_hop
        )

    @staticmethod
    def _tim_cot(df: pd.DataFrame, ung_vien: list[str]) -> str | None:
        """Tra ve ten cot dau tien trong danh sach ung vien co mat trong df."""
        return next((c for c in ung_vien if c in df.columns), None)

    def _ten_nguon_chuan(self, ten_cot: str) -> str:
        """Chuan hoa ten cot san luong ve ten nguon chuan theo cau_hinh.yaml."""
        ten = str(ten_cot).strip().lower()
        for hau_to in (" generation", "_generation", "_twh"):
            ten = ten.removesuffix(hau_to)
        return self._bo_tong_hop.chuan_hoa_nguon.get(ten, ten)

    def _lay_cot_san_luong(self, df: pd.DataFrame, ten_nguon: str) -> pd.Series:
        """Lay san luong (TWh) cua mot nguon; tai tao tu Share neu thieu cot TWh."""
        ten_chuan = ten_nguon.strip().lower()
        if ten_chuan == "fossil":
            return pd.to_numeric(df["Fossil Generation"], errors="coerce")

        cot_truc_tiep = [
            col
            for col in df.columns
            if self._ten_nguon_chuan(col) == ten_chuan
            and not str(col).strip().lower().endswith("share")
            and str(col).strip().lower() not in self._bo_tong_hop.cot_khong_phai_nguon
        ]
        if cot_truc_tiep:
            return tinh_tong(df, cot_truc_tiep)

        cot_share = f"{ten_chuan.capitalize()} Share"
        if cot_share in df.columns and "Total Generation" in df.columns:
            ty_trong = pd.to_numeric(df[cot_share], errors="coerce")
            tong = pd.to_numeric(df["Total Generation"], errors="coerce")
            return (ty_trong / 100.0) * tong
        return pd.Series(np.nan, index=df.index, dtype=float)

    def _tong_hop_theo_nhom(
        self,
        df_sach: pd.DataFrame,
        cot_nhom: list[str],
    ) -> pd.DataFrame:
        """Cong san luong (TWh) theo nhom roi chia lai ty trong de khong sai lech."""
        col_iso3 = self._tim_cot(df_sach, self._ung_vien_iso3)
        lam_viec = df_sach.copy()
        lam_viec["_gen_total"] = pd.to_numeric(
            lam_viec["Total Generation"], errors="coerce"
        )
        lam_viec["_gen_renewable"] = pd.to_numeric(
            lam_viec["Renewable Generation"], errors="coerce"
        )
        lam_viec["_gen_fossil"] = pd.to_numeric(
            lam_viec["Fossil Generation"], errors="coerce"
        )
        lam_viec["_gen_hydro"] = self._lay_cot_san_luong(lam_viec, "hydro")
        lam_viec["_gen_wind"] = self._lay_cot_san_luong(lam_viec, "wind")
        lam_viec["_gen_solar"] = self._lay_cot_san_luong(lam_viec, "solar")
        lam_viec["_gen_nuclear"] = self._lay_cot_san_luong(lam_viec, "nuclear")

        cot_sl = [
            "_gen_hydro",
            "_gen_wind",
            "_gen_solar",
            "_gen_nuclear",
            "_gen_renewable",
            "_gen_fossil",
            "_gen_total",
        ]
        nhom = lam_viec.groupby(cot_nhom, dropna=False, sort=False)
        tong = nhom[cot_sl].sum(min_count=1)
        tong["Renewable Share Median"] = nhom["Renewable Share"].median()
        tong["so_quan_sat"] = nhom.size().astype(int)
        tong["so_quoc_gia"] = (
            nhom[col_iso3].nunique().astype(int)
            if col_iso3 is not None
            else tong["so_quan_sat"]
        )
        tong = tong.reset_index()

        so_le = self._lam_tron_bang
        kq = tong[cot_nhom].copy()
        bang_cot_gen = (
            ("Total Generation", "_gen_total"),
            ("Renewable Generation", "_gen_renewable"),
            ("Fossil Generation", "_gen_fossil"),
            ("Hydro Generation", "_gen_hydro"),
            ("Wind Generation", "_gen_wind"),
            ("Solar Generation", "_gen_solar"),
            ("Nuclear Generation", "_gen_nuclear"),
        )
        for ten_ra, ten_noi in bang_cot_gen:
            kq[ten_ra] = tong[ten_noi].round(so_le)

        bang_cot_share = (
            ("Hydro Share", "_gen_hydro"),
            ("Wind Share", "_gen_wind"),
            ("Solar Share", "_gen_solar"),
            ("Fossil Share", "_gen_fossil"),
            ("Renewable Share", "_gen_renewable"),
            ("Nuclear Share", "_gen_nuclear"),
        )
        for ten_ra, ten_noi in bang_cot_share:
            kq[ten_ra] = chia_phan_tram(tong[ten_noi], tong["_gen_total"]).round(so_le)

        kq["Renewable Share Median"] = tong["Renewable Share Median"].round(so_le)
        kq["so_quan_sat"] = tong["so_quan_sat"].astype(int)
        kq["so_quoc_gia"] = tong["so_quoc_gia"].astype(int)
        return kq

    def _co_cot_san_luong_nguon(self, df: pd.DataFrame) -> bool:
        """Kiem tra bang co chua it nhat mot cot san luong nguon phat noi dia."""
        bo_qua = (
            self._bo_tong_hop.cot_khong_phai_nguon
            | self._bo_tong_hop.nguon_khong_tinh_noi_dia
        )
        for col in df.columns:
            ten = str(col).strip().lower()
            if ten.startswith("_") or ten in bo_qua or ten.endswith("share"):
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                return True
        return False

    def chuan_bi_du_lieu_mua(
        self,
        df: pd.DataFrame,
        chi_mua_day_du: bool | None = None,
    ) -> pd.DataFrame:
        """Chuan bi va loc bang du lieu mua dung chi so Giai doan 2 (khong sua df).

        Tham so:
            df: Bang Ember Monthly sach dang dai hoac bang mua Giai doan 2.
            chi_mua_day_du: Co loc mua du thang; neu None doc tu cau_hinh.yaml.

        Tra ve:
            DataFrame sach theo (quoc gia, Year, Season) voi day du chi so Giai doan 2.

        Ngoai le:
            LoiDuLieuRong: Khi bang dau vao rong hoac het du lieu sau loc.
            LoiThieuCot: Khi thieu cot bat buoc.
            LoiDinhDangDuLieu: Khi Year, Season hoac chi so san luong/ty trong sai kieu.
        """
        if df is None or df.empty:
            raise LoiDuLieuRong("Bang du lieu dau vao cho phan tich mua bi rong.")

        loc_mua_du = self._chi_mua_day_du if chi_mua_day_du is None else chi_mua_day_du
        ban = df.copy()
        so_dong_vao = len(ban)

        la_dang_dai = (
            self._cot_nguon_dai in ban.columns
            and self._cot_san_luong_dai in ban.columns
            and bool(set(self._ung_vien_ngay) & set(ban.columns))
        )

        if la_dang_dai:
            df_mua = self._bo_tong_hop.tong_hop_theo_mua(ban)
            df_mua = self._bo_tong_hop.tinh_ty_trong(df_mua)
        else:
            col_season = self._tim_cot(ban, self._ung_vien_mua)
            col_year = self._tim_cot(ban, self._ung_vien_nam)
            if col_season is None or col_year is None:
                raise LoiThieuCot(
                    "Bang dau vao phai co cot nam/mua hoac la Ember Monthly dang dai."
                )
            df_mua = ban.rename(columns={col_season: "Season", col_year: "Year"})

            thieu_gd2 = set(self._cot_chi_so_gd2) - set(df_mua.columns)
            if thieu_gd2:
                if self._co_cot_san_luong_nguon(df_mua):
                    df_mua = self._bo_tong_hop.tinh_ty_trong(df_mua)
                else:
                    raise LoiThieuCot(
                        f"Bang mua thieu cot chi so Giai doan 2: "
                        f"{', '.join(sorted(thieu_gd2))}."
                    )

        nam_so = pd.to_numeric(df_mua["Year"], errors="coerce")
        if nam_so.isna().all() or nam_so.isna().any() or (nam_so % 1 != 0).any():
            raise LoiDinhDangDuLieu("Cot 'Year' chua gia tri nam khong hop le.")
        df_mua["Year"] = nam_so.astype(int)

        df_mua["Season"] = df_mua["Season"].where(
            df_mua["Season"].isna(), df_mua["Season"].astype(str).str.strip()
        )
        if df_mua["Season"].isna().all():
            raise LoiDinhDangDuLieu("Cot 'Season' toan gia tri thieu.")
        mua_sai = sorted(set(df_mua["Season"].dropna()) - set(self._thu_tu_mua))
        if mua_sai:
            raise LoiDinhDangDuLieu(
                f"Ten mua khong nam trong quy uoc cau_hinh.yaml: {mua_sai}."
            )

        for cot in self._cot_chi_so_gd2:
            if cot not in df_mua.columns:
                raise LoiThieuCot(f"Thieu cot bat buoc '{cot}'.")
            df_mua[cot] = pd.to_numeric(df_mua[cot], errors="coerce")
            if df_mua[cot].isna().all():
                raise LoiDinhDangDuLieu(f"Cot '{cot}' toan gia tri thieu hoac sai kieu.")

        trong_nam = (df_mua["Year"] >= self._nam_dau) & (df_mua["Year"] <= self._nam_cuoi)
        so_ngoai_nam = int((~trong_nam).sum())
        df_mua = df_mua[trong_nam].copy()

        so_mua_thieu = 0
        if loc_mua_du and self._cot_mua_day_du in df_mua.columns:
            hop_le_mua = df_mua[self._cot_mua_day_du].fillna(False).astype(bool)
            so_mua_thieu = int((~hop_le_mua).sum())
            df_mua = df_mua[hop_le_mua].copy()

        hop_le_mau = (
            df_mua["Season"].notna()
            & df_mua["Total Generation"].notna()
            & (df_mua["Total Generation"] > 0)
        )
        df_mua = df_mua[hop_le_mau].copy()
        if df_mua.empty:
            raise LoiDuLieuRong(
                f"Khong con ban ghi hop le nao trong giai doan "
                f"{self._nam_dau}-{self._nam_cuoi}."
            )

        thu_tu_map = {m: i for i, m in enumerate(self._thu_tu_mua)}
        col_iso3 = self._tim_cot(df_mua, self._ung_vien_iso3)
        df_mua["_thu_tu"] = df_mua["Season"].map(thu_tu_map)
        cot_sx = [col_iso3, "Year", "_thu_tu"] if col_iso3 else ["Year", "_thu_tu"]
        df_mua = df_mua.sort_values(cot_sx).drop(columns=["_thu_tu"]).reset_index(drop=True)

        NHAT_KY.info(
            "Chuan bi du lieu mua (%d-%d): vao=%d, ra=%d, ngoai_nam=%d, mua_thieu=%d.",
            self._nam_dau,
            self._nam_cuoi,
            so_dong_vao,
            len(df_mua),
            so_ngoai_nam,
            so_mua_thieu,
        )
        return df_mua

    def _tong_hop_mua_tu_df_sach(self, df_sach: pd.DataFrame) -> pd.DataFrame:
        """Tong hop co cau theo mua tu bang du lieu mua da chuan hoa."""
        bang = self._tong_hop_theo_nhom(df_sach, cot_nhom=["Season"])
        quy_uoc_str = {
            m: ",".join(str(t) for t in ds)
            for m, ds in self.quy_uoc_mua_mo_ta.items()
        }
        bang.insert(1, "quy_uoc_thang", bang["Season"].map(quy_uoc_str))
        thu_tu_map = {m: i for i, m in enumerate(self._thu_tu_mua)}
        bang["_thu_tu"] = bang["Season"].map(thu_tu_map)
        return bang.sort_values("_thu_tu").drop(columns=["_thu_tu"]).reset_index(drop=True)

    def _xu_huong_tu_df_sach(self, df_sach: pd.DataFrame) -> pd.DataFrame:
        """Tinh xu huong ty trong tai tao theo nam-mua tu bang da chuan hoa."""
        bang = self._tong_hop_theo_nhom(df_sach, cot_nhom=["Year", "Season"])
        bang = bang.sort_values(["Season", "Year"]).reset_index(drop=True)

        so_le = self._lam_tron_bang
        nam_lien_ke = bang.groupby("Season")["Year"].diff() == 1
        yoy = bang.groupby("Season")["Renewable Share"].diff()
        bang["bien_dong_yoy_diem_pt"] = yoy.where(nam_lien_ke, np.nan).round(so_le)

        tk_nam = bang.groupby("Year")["Renewable Share"].agg(["min", "max", "count"])
        bien_do = (tk_nam["max"] - tk_nam["min"]).where(tk_nam["count"] >= 2, np.nan)
        bang["bien_do_mua_trong_nam"] = bang["Year"].map(bien_do).round(so_le)

        thu_tu_map = {m: i for i, m in enumerate(self._thu_tu_mua)}
        bang["_thu_tu"] = bang["Season"].map(thu_tu_map)
        return (
            bang.sort_values(["Year", "_thu_tu"])
            .drop(columns=["_thu_tu"])
            .reset_index(drop=True)
        )

    def tong_hop_co_cau_theo_mua(
        self,
        df: pd.DataFrame,
        chi_mua_day_du: bool | None = None,
    ) -> pd.DataFrame:
        """Tong hop va so sanh ty trong thuy dien, gio, mat troi, hoa thach theo mua.

        Tham so:
            df: Bang Ember Monthly sach hoac bang mua Giai doan 2.
            chi_mua_day_du: Co loc mua du thang; neu None doc tu cau_hinh.yaml.

        Tra ve:
            DataFrame gom 1 dong moi mua kem quy uoc thang, san luong va ty trong (%).

        Ngoai le:
            LoiDuLieuRong: Khi du lieu rong.
            LoiThieuCot: Khi thieu cot bat buoc.
            LoiDinhDangDuLieu: Khi du lieu sai kieu hoac sai ten mua.
        """
        df_sach = self.chuan_bi_du_lieu_mua(df, chi_mua_day_du=chi_mua_day_du)
        return self._tong_hop_mua_tu_df_sach(df_sach)

    def xu_huong_tai_tao_theo_mua_va_nam(
        self,
        df: pd.DataFrame,
        chi_mua_day_du: bool | None = None,
    ) -> pd.DataFrame:
        """Phan tich su thay doi ty trong dien tai tao giua cac mua qua cac nam.

        Tham so:
            df: Bang Ember Monthly sach hoac bang mua Giai doan 2.
            chi_mua_day_du: Co loc mua du thang; neu None doc tu cau_hinh.yaml.

        Tra ve:
            DataFrame theo tung cap (Year, Season) kem bien dong YoY va bien do mua.

        Ngoai le:
            LoiDuLieuRong: Khi du lieu rong.
            LoiThieuCot: Khi thieu cot bat buoc.
            LoiDinhDangDuLieu: Khi du lieu sai kieu hoac sai ten mua.
        """
        df_sach = self.chuan_bi_du_lieu_mua(df, chi_mua_day_du=chi_mua_day_du)
        return self._xu_huong_tu_df_sach(df_sach)

    def xac_dinh_mua_khac_biet(
        self,
        bang_theo_mua: pd.DataFrame,
        bang_theo_nam_mua: pd.DataFrame,
    ) -> dict[str, Any]:
        """Xac dinh mua co co cau nguon dien hoac ty trong tai tao khac biet dang chu y.

        Tham so:
            bang_theo_mua: Bang ket qua tu tong_hop_co_cau_theo_mua.
            bang_theo_nam_mua: Bang ket qua tu xu_huong_tai_tao_theo_mua_va_nam.

        Tra ve:
            Tu dien tom tat cac chi so noi bat, mua cao/thap nhat va bien do nguon.

        Ngoai le:
            LoiDuLieuRong: Khi mot trong hai bang rong.
            LoiThieuCot: Khi bang thieu cot can thiet.
            LoiDinhDangDuLieu: Khi cot ty trong toan gia tri thieu.
        """
        if bang_theo_mua is None or bang_theo_mua.empty:
            raise LoiDuLieuRong("Bang tong hop theo mua dang rong.")
        if bang_theo_nam_mua is None or bang_theo_nam_mua.empty:
            raise LoiDuLieuRong("Bang xu huong theo mua-nam dang rong.")

        for ten, bang, cot_can in (
            ("theo mua", bang_theo_mua, {"Season", "Renewable Share", "Fossil Share"}),
            ("theo mua-nam", bang_theo_nam_mua, {"Year", "Season", "Renewable Share"}),
        ):
            thieu = sorted(cot_can - set(bang.columns))
            if thieu:
                raise LoiThieuCot(f"Bang {ten} thieu cot: {', '.join(thieu)}.")

        mua_df = bang_theo_mua.copy()
        nam_df = bang_theo_nam_mua.copy()
        for col in ("Renewable Share", "Fossil Share"):
            mua_df[col] = pd.to_numeric(mua_df[col], errors="coerce")
            if mua_df[col].isna().all():
                raise LoiDinhDangDuLieu(f"Cot '{col}' trong bang theo mua toan thieu.")
        nam_df["Renewable Share"] = pd.to_numeric(
            nam_df["Renewable Share"], errors="coerce"
        )
        if nam_df["Renewable Share"].isna().all():
            raise LoiDinhDangDuLieu("Cot 'Renewable Share' trong bang mua-nam toan thieu.")

        so_le = self._lam_tron_tom_tat
        i_re_max = mua_df["Renewable Share"].idxmax()
        i_re_min = mua_df["Renewable Share"].idxmin()
        i_fo_max = mua_df["Fossil Share"].idxmax()
        i_fo_min = mua_df["Fossil Share"].idxmin()

        re_max = float(mua_df.loc[i_re_max, "Renewable Share"])
        re_min = float(mua_df.loc[i_re_min, "Renewable Share"])
        do_lech = mua_df["Renewable Share"] - float(mua_df["Renewable Share"].mean())
        i_lech = do_lech.abs().idxmax()

        bien_do_nguon: dict[str, dict[str, Any]] = {}
        nguon_manh_nhat, bien_do_max = "", -1.0
        for nguon in self._nguon_chinh:
            cot_share = f"{nguon.capitalize()} Share"
            if cot_share not in mua_df.columns:
                continue
            chuoi = pd.to_numeric(mua_df[cot_share], errors="coerce")
            if chuoi.isna().all():
                continue
            im, in_ = chuoi.idxmax(), chuoi.idxmin()
            vm, vn = float(chuoi.loc[im]), float(chuoi.loc[in_])
            bd = round(vm - vn, so_le)
            bien_do_nguon[nguon] = {
                "mua_cao_nhat": str(mua_df.loc[im, "Season"]),
                "gia_tri_cao_nhat": round(vm, so_le),
                "mua_thap_nhat": str(mua_df.loc[in_, "Season"]),
                "gia_tri_thap_nhat": round(vn, so_le),
                "bien_do_diem_pt": bd,
            }
            if bd > bien_do_max:
                bien_do_max, nguon_manh_nhat = bd, nguon

        tk_nam = nam_df.groupby("Year")["Renewable Share"].agg(["min", "max", "count"])
        nam_du = tk_nam[tk_nam["count"] >= 2]
        if not nam_du.empty:
            bd_nam = nam_du["max"] - nam_du["min"]
            nam_bd_max = int(bd_nam.idxmax())
            gt_bd_max = round(float(bd_nam.loc[nam_bd_max]), so_le)
        else:
            nam_bd_max, gt_bd_max = int(nam_df["Year"].min()), 0.0

        thay_doi_mua: dict[str, dict[str, Any]] = {}
        for mua in self._thu_tu_mua:
            nhom = (
                nam_df[nam_df["Season"] == mua]
                .dropna(subset=["Renewable Share"])
                .sort_values("Year")
            )
            if nhom.empty:
                continue
            dau, cuoi = nhom.iloc[0], nhom.iloc[-1]
            v_dau, v_cuoi = float(dau["Renewable Share"]), float(cuoi["Renewable Share"])
            thay_doi_mua[mua] = {
                "nam_dau": int(dau["Year"]),
                "gia_tri_dau": round(v_dau, so_le),
                "nam_cuoi": int(cuoi["Year"]),
                "gia_tri_cuoi": round(v_cuoi, so_le),
                "thay_doi_diem_pt": round(v_cuoi - v_dau, so_le),
            }

        co_qg = "so_quoc_gia" in nam_df.columns
        return {
            "pham_vi_nam": {
                "nam_dau": int(nam_df["Year"].min()),
                "nam_cuoi": int(nam_df["Year"].max()),
            },
            "quy_uoc_mua": self.quy_uoc_mua_mo_ta,
            "mua_tai_tao_cao_nhat": str(mua_df.loc[i_re_max, "Season"]),
            "ty_trong_tai_tao_cao_nhat": round(re_max, so_le),
            "mua_tai_tao_thap_nhat": str(mua_df.loc[i_re_min, "Season"]),
            "ty_trong_tai_tao_thap_nhat": round(re_min, so_le),
            "chenh_lech_tai_tao_giua_mua_diem_pt": round(re_max - re_min, so_le),
            "mua_hoa_thach_cao_nhat": str(mua_df.loc[i_fo_max, "Season"]),
            "ty_trong_hoa_thach_cao_nhat": round(
                float(mua_df.loc[i_fo_max, "Fossil Share"]), so_le
            ),
            "mua_hoa_thach_thap_nhat": str(mua_df.loc[i_fo_min, "Season"]),
            "ty_trong_hoa_thach_thap_nhat": round(
                float(mua_df.loc[i_fo_min, "Fossil Share"]), so_le
            ),
            "mua_lech_manh_nhat": str(mua_df.loc[i_lech, "Season"]),
            "do_lech_so_voi_trung_binh_diem_pt": round(
                float(do_lech.loc[i_lech]), so_le
            ),
            "nguon_bien_dong_mua_manh_nhat": nguon_manh_nhat,
            "bien_do_nguon_manh_nhat_diem_pt": round(max(bien_do_max, 0.0), so_le),
            "bien_do_theo_nguon": bien_do_nguon,
            "nam_chenh_lech_mua_lon_nhat": nam_bd_max,
            "chenh_lech_mua_lon_nhat_diem_pt": gt_bd_max,
            "thay_doi_tai_tao_qua_cac_nam": thay_doi_mua,
            "so_quoc_gia_toi_thieu": int(nam_df["so_quoc_gia"].min()) if co_qg else 0,
            "so_quoc_gia_toi_da": int(nam_df["so_quoc_gia"].max()) if co_qg else 0,
        }


    def chay_phan_tich(
        self,
        df: pd.DataFrame,
        thu_muc_ra: str | Path | None = None,
        chi_mua_day_du: bool | None = None,
        ghi_tep: bool = True,
    ) -> dict[str, Any]:
        """Chay tron bo phan tich theo mua va tuy chon xuat 3 tep ket qua.

        Tham so:
            df: Bang Ember Monthly sach hoac bang mua Giai doan 2.
            thu_muc_ra: Thu muc xuat tep; neu None doc duong_dan.phan_tich_mua.
            chi_mua_day_du: Co loc mua du thang; neu None doc tu cau_hinh.yaml.
            ghi_tep: True de ghi tep ra dia; False chi tinh trong bo nho.

        Tra ve:
            Tu dien chua cac bang ket qua, tom tat khac biet va duong dan tep xuat ra.

        Ngoai le:
            LoiDuLieuRong: Khi du lieu rong.
            LoiThieuCot: Khi thieu cot bat buoc.
            LoiDinhDangDuLieu: Khi du lieu sai kieu hoac sai quy uoc mua.
        """
        df_mua = self.chuan_bi_du_lieu_mua(df, chi_mua_day_du=chi_mua_day_du)
        bang_theo_mua = self._tong_hop_mua_tu_df_sach(df_mua)
        bang_theo_nam_mua = self._xu_huong_tu_df_sach(df_mua)
        khac_biet = self.xac_dinh_mua_khac_biet(bang_theo_mua, bang_theo_nam_mua)

        tep_da_luu: list[Path] = []
        if ghi_tep:
            dich = self._thu_muc_mac_dinh if thu_muc_ra is None else Path(thu_muc_ra)
            dich.mkdir(parents=True, exist_ok=True)
            tep_mua = dich / self._ten_tep["co_cau"]
            tep_nam = dich / self._ten_tep["xu_huong"]
            tep_json = dich / self._ten_tep["tom_tat"]

            bang_theo_mua.to_csv(tep_mua, index=False, encoding=self._encoding)
            bang_theo_nam_mua.to_csv(tep_nam, index=False, encoding=self._encoding)
            tep_json.write_text(
                json.dumps(khac_biet, ensure_ascii=False, indent=2),
                encoding=self._encoding,
            )
            tep_da_luu = [tep_mua, tep_nam, tep_json]
            NHAT_KY.info("Da xuat %d tep phan tich mua tai '%s'.", len(tep_da_luu), dich)

        return {
            "du_lieu_mua": df_mua,
            "bang_theo_mua": bang_theo_mua,
            "bang_theo_nam_mua": bang_theo_nam_mua,
            "khac_biet": khac_biet,
            "tep_da_luu": tep_da_luu,
        }


def tong_hop_co_cau_theo_mua(
    df: pd.DataFrame,
    config: QuanLyCauHinh | dict[str, Any] | str | Path | None = None,
    chi_mua_day_du: bool | None = None,
) -> pd.DataFrame:
    """Ham vo mong tong hop co cau nguon dien theo mua tu du lieu Giai doan 2.

    Tham so:
        df: Bang Ember Monthly sach hoac bang mua Giai doan 2.
        config: QuanLyCauHinh, dict, duong dan cau_hinh.yaml hoac None.
        chi_mua_day_du: Co loc mua du thang; neu None doc tu cau_hinh.yaml.

    Tra ve:
        DataFrame thong ke san luong va ty trong cac nguon chinh theo mua.

    Ngoai le:
        LoiDuLieuRong: Khi du lieu rong.
        LoiThieuCot: Khi thieu cot bat buoc.
        LoiDinhDangDuLieu: Khi du lieu hoac cau hinh khong hop le.
    """
    return PhanTichTheoMua(config=config).tong_hop_co_cau_theo_mua(
        df, chi_mua_day_du=chi_mua_day_du
    )


def xu_huong_tai_tao_theo_mua_va_nam(
    df: pd.DataFrame,
    config: QuanLyCauHinh | dict[str, Any] | str | Path | None = None,
    chi_mua_day_du: bool | None = None,
) -> pd.DataFrame:
    """Ham vo mong phan tich xu huong ty trong tai tao theo mua qua cac nam.

    Tham so:
        df: Bang Ember Monthly sach hoac bang mua Giai doan 2.
        config: QuanLyCauHinh, dict, duong dan cau_hinh.yaml hoac None.
        chi_mua_day_du: Co loc mua du thang; neu None doc tu cau_hinh.yaml.

    Tra ve:
        DataFrame theo tung cap (Year, Season) kem bien dong YoY.

    Ngoai le:
        LoiDuLieuRong: Khi du lieu rong.
        LoiThieuCot: Khi thieu cot bat buoc.
        LoiDinhDangDuLieu: Khi du lieu hoac cau hinh khong hop le.
    """
    return PhanTichTheoMua(config=config).xu_huong_tai_tao_theo_mua_va_nam(
        df, chi_mua_day_du=chi_mua_day_du
    )


def xac_dinh_mua_khac_biet(
    bang_theo_mua: pd.DataFrame,
    bang_theo_nam_mua: pd.DataFrame,
    config: QuanLyCauHinh | dict[str, Any] | str | Path | None = None,
) -> dict[str, Any]:
    """Ham vo mong xac dinh mua co co cau va ty trong tai tao khac biet dang chu y.

    Tham so:
        bang_theo_mua: Bang tong hop theo mua.
        bang_theo_nam_mua: Bang xu huong theo mua va nam.
        config: QuanLyCauHinh, dict, duong dan cau_hinh.yaml hoac None.

    Tra ve:
        Tu dien chi tiet cac mua noi bat va bien do theo nguon.

    Ngoai le:
        LoiDuLieuRong: Khi bang dau vao rong.
        LoiThieuCot: Khi thieu cot can thiet.
        LoiDinhDangDuLieu: Khi du lieu khong hop le.
    """
    return PhanTichTheoMua(config=config).xac_dinh_mua_khac_biet(
        bang_theo_mua, bang_theo_nam_mua
    )


def chay_phan_tich_mua(
    df: pd.DataFrame,
    thu_muc_ra: str | Path | None = None,
    config: QuanLyCauHinh | dict[str, Any] | str | Path | None = None,
    chi_mua_day_du: bool | None = None,
    ghi_tep: bool = True,
) -> dict[str, Any]:
    """Ham vo mong chay tron bo quy trinh phan tich co cau nguon dien theo mua.

    Tham so:
        df: Bang Ember Monthly sach hoac bang mua Giai doan 2.
        thu_muc_ra: Thu muc xuat tep ket qua; neu None doc tu cau_hinh.yaml.
        config: QuanLyCauHinh, dict, duong dan cau_hinh.yaml hoac None.
        chi_mua_day_du: Co loc mua du thang; neu None doc tu cau_hinh.yaml.
        ghi_tep: True de ghi tep ket qua ra dia; False chi tinh trong bo nho.

    Tra ve:
        Tu dien chua cac bang ket qua, tom tat khac biet va duong dan tep xuat ra.

    Ngoai le:
        LoiDuLieuRong: Khi du lieu rong.
        LoiThieuCot: Khi thieu cot bat buoc.
        LoiDinhDangDuLieu: Khi du lieu hoac cau hinh khong hop le.
    """
    return PhanTichTheoMua(config=config).chay_phan_tich(
        df, thu_muc_ra=thu_muc_ra, chi_mua_day_du=chi_mua_day_du, ghi_tep=ghi_tep
    )


#-------------------------------------------------------------------
class PhanTichXuHuongNam:
    """Phan tich xu huong co cau nguon dien theo nam tu ket qua Ember Yearly.

    Tham so:
        df_nam: Bang du lieu theo nam da tinh san luong va ty trong o Giai doan 2.
        cau_hinh: QuanLyCauHinh, dict, duong dan cau_hinh.yaml hoac None.

    Tra ve:
        Doi tuong PhanTichXuHuongNam.

    Ngoai le:
        LoiDuLieuRong: Khi bang du lieu rong hoac khong con dong trong khoang nam.
        LoiThieuCot: Khi thieu cot bat buoc.
        LoiDinhDangDuLieu: Khi trung khoa (iso3, Year) hoac sai cau hinh.
    """

    def __init__(
        self,
        df_nam: pd.DataFrame,
        cau_hinh: QuanLyCauHinh | dict[str, Any] | str | Path | None = None,
    ) -> None:
        """Khoi tao bo phan tich xu huong theo nam va chuan hoa du lieu dau vao.

        Tham so:
            df_nam: Bang du lieu Ember Yearly da tinh ty trong tu Giai doan 2.
            cau_hinh: Doi tuong QuanLyCauHinh, dict, duong dan YAML hoac None.

        Tra ve:
            Khong tra ve gia tri.

        Ngoai le:
            LoiDuLieuRong: Khi bang du lieu rong hoac het dong sau khi loc nam.
            LoiThieuCot: Khi thieu cot bat buoc hoac thieu cot nam.
            LoiDinhDangDuLieu: Khi cot nam sai kieu, trung khoa hoac sai cau hinh.
        """
        self._cau_hinh = self._doc_cau_hinh(cau_hinh)
        self._nam_bat_dau, self._nam_ket_thuc = self._lay_khoang_nam(self._cau_hinh)
        self._thu_muc_ket_qua = self._lay_thu_muc_ket_qua(self._cau_hinh)
        self._du_lieu = self._chuan_bi_du_lieu(df_nam)

    @staticmethod
    def _doc_cau_hinh(
        cau_hinh: QuanLyCauHinh | dict[str, Any] | str | Path | None,
    ) -> dict[str, Any]:
        """Doc tu dien cau hinh tu QuanLyCauHinh, dict hoac duong dan YAML."""
        if isinstance(cau_hinh, QuanLyCauHinh):
            return cau_hinh.du_lieu
        if isinstance(cau_hinh, dict):
            return cau_hinh
        if cau_hinh is None or isinstance(cau_hinh, (str, Path)):
            duong_dan = DUONG_DAN_CAU_HINH_MAC_DINH if cau_hinh is None else cau_hinh
            return tai_cau_hinh(duong_dan)
        raise LoiDinhDangDuLieu("cau_hinh phai la QuanLyCauHinh, dict, str hoac Path.")

    @staticmethod
    def _lay_khoang_nam(cau_hinh: dict[str, Any]) -> tuple[int, int]:
        """Lay nam_bat_dau va nam_ket_thuc tu phan_tich trong cau hinh."""
        phan_tich = cau_hinh.get("phan_tich")
        if not isinstance(phan_tich, dict):
            raise LoiDinhDangDuLieu("Thieu muc 'phan_tich' trong cau hinh.")
        if "nam_bat_dau" not in phan_tich or "nam_ket_thuc" not in phan_tich:
            raise LoiDinhDangDuLieu(
                "Thieu 'nam_bat_dau' hoac 'nam_ket_thuc' trong 'phan_tich'."
            )
        nam_dau = phan_tich["nam_bat_dau"]
        nam_cuoi = phan_tich["nam_ket_thuc"]
        if isinstance(nam_dau, bool) or isinstance(nam_cuoi, bool):
            raise LoiDinhDangDuLieu("Khoang nam phai la so nguyen.")
        if not isinstance(nam_dau, int) or not isinstance(nam_cuoi, int):
            raise LoiDinhDangDuLieu("Khoang nam phai la so nguyen.")
        if nam_dau > nam_cuoi:
            raise LoiDinhDangDuLieu(f"Khoang nam khong hop le: {nam_dau} > {nam_cuoi}.")
        return nam_dau, nam_cuoi

    @staticmethod
    def _lay_thu_muc_ket_qua(cau_hinh: dict[str, Any]) -> Path:
        """Lay thu muc luu ket qua phan tich theo nam tu duong_dan.ket_qua."""
        duong_dan = cau_hinh.get("duong_dan", {})
        goc_kq = "ket_qua"
        if isinstance(duong_dan, dict) and duong_dan.get("ket_qua"):
            goc_kq = str(duong_dan["ket_qua"])
        return Path(goc_kq) / "phan_tich_nam"

    def _chuan_bi_du_lieu(self, df_nam: pd.DataFrame) -> pd.DataFrame:
        """Kiem tra cot, chuan hoa kieu so, loc khoang nam va kiem tra trung khoa."""
        if df_nam is None or df_nam.empty:
            raise LoiDuLieuRong("Bang du lieu dau vao cho phan tich nam bi rong.")

        bang = df_nam.copy()
        if "Year" not in bang.columns:
            if "year" in bang.columns:
                bang = bang.rename(columns={"year": "Year"})
            else:
                raise LoiThieuCot("Thieu cot nam ('Year' hoac 'year') trong du lieu.")

        cot_thieu = [c for c in COT_BAT_BUOC_PHAN_TICH_NAM if c not in bang.columns]
        if cot_thieu:
            raise LoiThieuCot(
                f"Bang du lieu thieu cac cot bat buoc: {', '.join(cot_thieu)}."
            )

        bang["country"] = bang["country"].astype("string").str.strip()
        bang["iso3"] = bang["iso3"].astype("string").str.strip().str.upper()

        nam_so = pd.to_numeric(bang["Year"], errors="coerce")
        if nam_so.isna().any():
            raise LoiDinhDangDuLieu("Cot 'Year' chua gia tri nam khong hop le.")
        bang["Year"] = nam_so.astype(int)

        cot_so = [
            "Total Generation",
            "Renewable Generation",
            "Fossil Generation",
            "Renewable Share",
            "Fossil Share",
            "Hydro Share",
            "Wind Share",
            "Solar Share",
            "hydro",
            "wind",
            "solar",
            "nuclear",
            "bioenergy",
            "other_renewables",
        ]
        for cot in cot_so:
            if cot in bang.columns:
                bang[cot] = pd.to_numeric(bang[cot], errors="coerce")

        trong_khoang = (bang["Year"] >= self._nam_bat_dau) & (
            bang["Year"] <= self._nam_ket_thuc
        )
        bang = bang[trong_khoang].copy()
        if bang.empty:
            raise LoiDuLieuRong(
                f"Khong con dong nao trong khoang nam "
                f"{self._nam_bat_dau}-{self._nam_ket_thuc}."
            )

        if bang.duplicated(subset=["iso3", "Year"]).any():
            raise LoiDinhDangDuLieu(
                "Phat hien ban ghi trung khoa (iso3, Year) trong du lieu nam."
            )

        return bang.sort_values(["Year", "iso3"]).reset_index(drop=True)

    @classmethod
    def tu_tep_cau_hinh(
        cls,
        df_nam: pd.DataFrame,
        duong_dan: str | Path = DUONG_DAN_CAU_HINH_MAC_DINH,
    ) -> PhanTichXuHuongNam:
        """Tao PhanTichXuHuongNam bang cach doc tep cau_hinh.yaml qua QuanLyCauHinh.

        Tham so:
            df_nam: Bang du lieu theo nam da tinh ty trong tu Giai doan 2.
            duong_dan: Duong dan toi tep cau_hinh.yaml.

        Tra ve:
            Doi tuong PhanTichXuHuongNam.

        Ngoai le:
            CauHinhError: Khi tep cau hinh khong ton tai hoac sai cu phap.
            LoiDuLieuRong: Khi bang du lieu rong.
            LoiThieuCot: Khi thieu cot bat buoc.
        """
        return cls(df_nam=df_nam, cau_hinh=QuanLyCauHinh(duong_dan))

    @property
    def du_lieu(self) -> pd.DataFrame:
        """Tra ve ban sao bang du lieu da loc theo khoang nam nghien cuu.

        Tham so:
            Khong co tham so.

        Tra ve:
            DataFrame chua du lieu cac quoc gia trong giai doan cau hinh.

        Ngoai le:
            Khong phat ngoai le.
        """
        return self._du_lieu.copy()

    @property
    def khoang_nam(self) -> tuple[int, int]:
        """Tra ve cap (nam_bat_dau, nam_ket_thuc) dang dung de phan tich.

        Tham so:
            Khong co tham so.

        Tra ve:
            Tuple gom hai so nguyen (nam_bat_dau, nam_ket_thuc).

        Ngoai le:
            Khong phat ngoai le.
        """
        return (self._nam_bat_dau, self._nam_ket_thuc)

    def __len__(self) -> int:
        """Tra ve so dong (quoc gia - nam) trong bang phan tich.

        Tham so:
            Khong co tham so.

        Tra ve:
            So nguyen la tong so ban ghi.

        Ngoai le:
            Khong phat ngoai le.
        """
        return len(self._du_lieu)

    def __repr__(self) -> str:
        """Tra ve chuoi mo ta ngan gon doi tuong PhanTichXuHuongNam.

        Tham so:
            Khong co tham so.

        Tra ve:
            Chuoi ghi so dong, so quoc gia va khoang nam phan tich.

        Ngoai le:
            Khong phat ngoai le.
        """
        so_nuoc = int(self._du_lieu["iso3"].nunique())
        return (
            f"PhanTichXuHuongNam(so_dong={len(self)}, so_quoc_gia={so_nuoc}, "
            f"nam={self._nam_bat_dau}-{self._nam_ket_thuc})"
        )

    def __eq__(self, doi_tuong_khac: object) -> bool:
        """So sanh hai PhanTichXuHuongNam theo khoang nam va noi dung bang.

        Tham so:
            doi_tuong_khac: Doi tuong can so sanh.

        Tra ve:
            True neu cung lop, cung khoang nam va cung du lieu.

        Ngoai le:
            Khong phat ngoai le.
        """
        if type(self) is not type(doi_tuong_khac):
            return False
        return (
            self.khoang_nam == doi_tuong_khac.khoang_nam
            and self._du_lieu.equals(doi_tuong_khac._du_lieu)
        )

    def _lay_san_luong_nguon(self, df: pd.DataFrame, ten_nguon: str) -> pd.Series:
        """Lay san luong (TWh) cua mot nguon tu cot san luong hoac tinh tu ty trong."""
        if ten_nguon in df.columns:
            return pd.to_numeric(df[ten_nguon], errors="coerce")
        cot_share = f"{ten_nguon.capitalize()} Share"
        if cot_share in df.columns:
            return pd.to_numeric(df[cot_share], errors="coerce") * df["Total Generation"] / 100.0
        return pd.Series(0.0, index=df.index, dtype=float)

    def thong_ke_co_cau_theo_nam(self) -> pd.DataFrame:
        """Tong hop co cau nguon dien theo tung nam theo hai cach ro rang.

        Cach 1 (cap quoc gia): trung vi va trung binh ty trong cua tung nuoc.
        Cach 2 (khu vuc): tong san luong cua nguon chia tong san luong toan khu vuc.
        Dong thoi tinh ty trong 4 nguon chinh va phan con lai (hat nhan + sinh khoi).

        Tham so:
            Khong co tham so.

        Tra ve:
            DataFrame thong ke theo tung nam voi day du san luong va ty trong (%).

        Ngoai le:
            Khong phat ngoai le chu dong.
        """
        df = self._du_lieu.copy()
        df["_hydro_twh"] = self._lay_san_luong_nguon(df, "hydro")
        df["_wind_twh"] = self._lay_san_luong_nguon(df, "wind")
        df["_solar_twh"] = self._lay_san_luong_nguon(df, "solar")
        df["_nuclear_twh"] = self._lay_san_luong_nguon(df, "nuclear")
        df["_bioenergy_twh"] = self._lay_san_luong_nguon(df, "bioenergy")
        df["_other_re_twh"] = self._lay_san_luong_nguon(df, "other_renewables")
        df["_tai_tao_khac_twh"] = tinh_tong(df, ["_bioenergy_twh", "_other_re_twh"])

        nhom = df.groupby("Year", sort=True)
        bang = pd.DataFrame(
            {
                "Year": sorted(df["Year"].unique()),
                "so_quoc_gia": nhom["iso3"].nunique().to_numpy(),
                "tong_san_luong_twh": nhom["Total Generation"].sum(min_count=1).to_numpy(),
                "san_luong_tai_tao_twh": nhom["Renewable Generation"].sum(min_count=1).to_numpy(),
                "san_luong_hoa_thach_twh": nhom["Fossil Generation"].sum(min_count=1).to_numpy(),
                "san_luong_thuy_dien_twh": nhom["_hydro_twh"].sum(min_count=1).to_numpy(),
                "san_luong_gio_twh": nhom["_wind_twh"].sum(min_count=1).to_numpy(),
                "san_luong_mat_troi_twh": nhom["_solar_twh"].sum(min_count=1).to_numpy(),
                "san_luong_hat_nhan_twh": nhom["_nuclear_twh"].sum(min_count=1).to_numpy(),
                "san_luong_tai_tao_khac_twh": nhom["_tai_tao_khac_twh"].sum(min_count=1).to_numpy(),
                "trung_vi_tai_tao_quoc_gia_pct": nhom["Renewable Share"].median().to_numpy(),
                "trung_binh_tai_tao_quoc_gia_pct": nhom["Renewable Share"].mean().to_numpy(),
                "trung_vi_hoa_thach_quoc_gia_pct": nhom["Fossil Share"].median().to_numpy(),
            }
        )

        mau = bang["tong_san_luong_twh"]
        bang["ty_trong_tai_tao_khu_vuc_pct"] = chia_phan_tram(
            bang["san_luong_tai_tao_twh"], mau
        )
        bang["ty_trong_hoa_thach_khu_vuc_pct"] = chia_phan_tram(
            bang["san_luong_hoa_thach_twh"], mau
        )
        bang["ty_trong_thuy_dien_khu_vuc_pct"] = chia_phan_tram(
            bang["san_luong_thuy_dien_twh"], mau
        )
        bang["ty_trong_gio_khu_vuc_pct"] = chia_phan_tram(
            bang["san_luong_gio_twh"], mau
        )
        bang["ty_trong_mat_troi_khu_vuc_pct"] = chia_phan_tram(
            bang["san_luong_mat_troi_twh"], mau
        )
        bang["ty_trong_hat_nhan_khu_vuc_pct"] = chia_phan_tram(
            bang["san_luong_hat_nhan_twh"], mau
        )
        bang["ty_trong_tai_tao_khac_khu_vuc_pct"] = chia_phan_tram(
            bang["san_luong_tai_tao_khac_twh"], mau
        )

        # Kiem tra pham vi 4 nguon chinh (Hydro + Wind + Solar + Fossil != 100%)
        cot_4_nguon = [
            "ty_trong_thuy_dien_khu_vuc_pct",
            "ty_trong_gio_khu_vuc_pct",
            "ty_trong_mat_troi_khu_vuc_pct",
            "ty_trong_hoa_thach_khu_vuc_pct",
        ]
        bang["tong_4_nguon_chinh_pct"] = tinh_tong(bang, cot_4_nguon)
        bang["phan_con_lai_pct"] = 100.0 - bang["tong_4_nguon_chinh_pct"]

        NHAT_KY.info(
            "Thong ke co cau theo nam xong: %d nam (%d-%d).",
            len(bang),
            int(bang["Year"].min()),
            int(bang["Year"].max()),
        )
        return bang

    def phan_tich_dich_chuyen_tai_tao_hoa_thach(
        self,
        bang_nam: pd.DataFrame | None = None,
    ) -> dict[str, Any]:
        """Tom tat muc thay doi ty trong tai tao va hoa thach trong giai doan.

        Tham so:
            bang_nam: Bang ket qua tu thong_ke_co_cau_theo_nam; None tu dong tinh.

        Tra ve:
            Tu dien chua cac chi so thay doi dau ky - cuoi ky va moc giao cat.

        Ngoai le:
            LoiDuLieuRong: Khi bang thong ke theo nam rong.
        """
        bang = self.thong_ke_co_cau_theo_nam() if bang_nam is None else bang_nam
        if bang.empty:
            raise LoiDuLieuRong("Bang thong ke theo nam rong.")

        bang = bang.sort_values("Year").reset_index(drop=True)
        dau = bang.iloc[0]
        cuoi = bang.iloc[-1]

        re_series = bang["ty_trong_tai_tao_khu_vuc_pct"].dropna()
        nam_dinh_re = int(bang.loc[re_series.idxmax(), "Year"]) if not re_series.empty else None
        re_dinh = float(re_series.max()) if not re_series.empty else float("nan")

        vuot = bang[
            bang["ty_trong_tai_tao_khu_vuc_pct"] > bang["ty_trong_hoa_thach_khu_vuc_pct"]
        ]
        nam_vuot = int(vuot.iloc[0]["Year"]) if not vuot.empty else None

        return {
            "nam_dau": int(dau["Year"]),
            "nam_cuoi": int(cuoi["Year"]),
            "tai_tao_dau_pct": round(float(dau["ty_trong_tai_tao_khu_vuc_pct"]), 2),
            "tai_tao_cuoi_pct": round(float(cuoi["ty_trong_tai_tao_khu_vuc_pct"]), 2),
            "thay_doi_tai_tao_pp": round(
                float(cuoi["ty_trong_tai_tao_khu_vuc_pct"] - dau["ty_trong_tai_tao_khu_vuc_pct"]),
                2,
            ),
            "hoa_thach_dau_pct": round(float(dau["ty_trong_hoa_thach_khu_vuc_pct"]), 2),
            "hoa_thach_cuoi_pct": round(float(cuoi["ty_trong_hoa_thach_khu_vuc_pct"]), 2),
            "thay_doi_hoa_thach_pp": round(
                float(
                    cuoi["ty_trong_hoa_thach_khu_vuc_pct"] - dau["ty_trong_hoa_thach_khu_vuc_pct"]
                ),
                2,
            ),
            "trung_vi_tai_tao_dau_pct": round(float(dau["trung_vi_tai_tao_quoc_gia_pct"]), 2),
            "trung_vi_tai_tao_cuoi_pct": round(float(cuoi["trung_vi_tai_tao_quoc_gia_pct"]), 2),
            "thay_doi_trung_vi_tai_tao_pp": round(
                float(
                    cuoi["trung_vi_tai_tao_quoc_gia_pct"] - dau["trung_vi_tai_tao_quoc_gia_pct"]
                ),
                2,
            ),
            "nam_tai_tao_cao_nhat": nam_dinh_re,
            "ty_trong_tai_tao_cao_nhat_pct": round(re_dinh, 2),
            "nam_tai_tao_vuot_hoa_thach": nam_vuot,
            "tong_4_nguon_trung_binh_pct": round(float(bang["tong_4_nguon_chinh_pct"].mean()), 2),
            "phan_con_lai_trung_binh_pct": round(float(bang["phan_con_lai_pct"].mean()), 2),
        }

    def tim_bien_dong_chu_y(
        self,
        bang_nam: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        """Tinh bien dong tung nam (diem phan tram) de phat hien nam dot bien.

        Tham so:
            bang_nam: Bang ket qua tu thong_ke_co_cau_theo_nam; None tu dong tinh.

        Tra ve:
            DataFrame ghi muc thay doi qua tung nam cho cac nguon chinh.

        Ngoai le:
            LoiDuLieuRong: Khi bang thong ke theo nam rong.
        """
        bang = self.thong_ke_co_cau_theo_nam() if bang_nam is None else bang_nam
        if bang.empty:
            raise LoiDuLieuRong("Bang thong ke theo nam rong.")

        bang = bang.sort_values("Year").reset_index(drop=True)
        ket_qua = pd.DataFrame(
            {
                "Year": bang["Year"],
                "so_quoc_gia": bang["so_quoc_gia"],
                "chenh_tai_tao_pp": bang["ty_trong_tai_tao_khu_vuc_pct"].diff(),
                "chenh_hoa_thach_pp": bang["ty_trong_hoa_thach_khu_vuc_pct"].diff(),
                "chenh_thuy_dien_pp": bang["ty_trong_thuy_dien_khu_vuc_pct"].diff(),
                "chenh_gio_pp": bang["ty_trong_gio_khu_vuc_pct"].diff(),
                "chenh_mat_troi_pp": bang["ty_trong_mat_troi_khu_vuc_pct"].diff(),
                "chenh_hat_nhan_pp": bang["ty_trong_hat_nhan_khu_vuc_pct"].diff(),
            }
        )
        return ket_qua

    def so_sanh_quoc_gia(
        self,
        nam_dau: int | None = None,
        nam_cuoi: int | None = None,
    ) -> pd.DataFrame:
        """So sanh ty trong dien tai tao va hoa thach cua cac quoc gia giua hai moc nam.

        Tham so:
            nam_dau: Nam moc ban dau; neu None lay nam nho nhat trong du lieu.
            nam_cuoi: Nam moc cuoi ky; neu None lay nam lon nhat trong du lieu.

        Tra ve:
            DataFrame xep hang cac quoc gia co mat o ca hai moc nam.

        Ngoai le:
            LoiDinhDangDuLieu: Khi nam_dau >= nam_cuoi hoac khong co du lieu o moc nam.
        """
        moc_dau = int(self._du_lieu["Year"].min()) if nam_dau is None else int(nam_dau)
        moc_cuoi = int(self._du_lieu["Year"].max()) if nam_cuoi is None else int(nam_cuoi)
        if moc_dau >= moc_cuoi:
            raise LoiDinhDangDuLieu(f"Moc nam so sanh khong hop le: {moc_dau} >= {moc_cuoi}.")

        bang_dau = self._du_lieu[self._du_lieu["Year"] == moc_dau].copy()
        bang_cuoi = self._du_lieu[self._du_lieu["Year"] == moc_cuoi].copy()
        if bang_dau.empty or bang_cuoi.empty:
            raise LoiDinhDangDuLieu(
                f"Khong du du lieu tai moc nam {moc_dau} hoac {moc_cuoi}."
            )

        bang_cuoi["hat_nhan_cuoi_pct"] = chia_phan_tram(
            self._lay_san_luong_nguon(bang_cuoi, "nuclear"),
            bang_cuoi["Total Generation"],
        )

        cot_dau = bang_dau[["iso3", "country", "Renewable Share", "Fossil Share"]].rename(
            columns={
                "Renewable Share": "tai_tao_dau_pct",
                "Fossil Share": "hoa_thach_dau_pct",
            }
        )
        cot_cuoi = bang_cuoi[
            [
                "iso3",
                "Total Generation",
                "Renewable Share",
                "Fossil Share",
                "Hydro Share",
                "Wind Share",
                "Solar Share",
                "hat_nhan_cuoi_pct",
            ]
        ].rename(
            columns={
                "Total Generation": "tong_san_luong_cuoi_twh",
                "Renewable Share": "tai_tao_cuoi_pct",
                "Fossil Share": "hoa_thach_cuoi_pct",
                "Hydro Share": "thuy_dien_cuoi_pct",
                "Wind Share": "gio_cuoi_pct",
                "Solar Share": "mat_troi_cuoi_pct",
            }
        )

        ket_qua = cot_dau.merge(cot_cuoi, on="iso3", how="inner")
        ket_qua["nam_dau"] = moc_dau
        ket_qua["nam_cuoi"] = moc_cuoi
        ket_qua["thay_doi_tai_tao_pp"] = ket_qua["tai_tao_cuoi_pct"] - ket_qua["tai_tao_dau_pct"]
        ket_qua["thay_doi_hoa_thach_pp"] = (
            ket_qua["hoa_thach_cuoi_pct"] - ket_qua["hoa_thach_dau_pct"]
        )
        return ket_qua.sort_values("thay_doi_tai_tao_pp", ascending=False).reset_index(drop=True)

    def chon_quoc_gia_tieu_bieu(
        self,
        bang_quoc_gia: pd.DataFrame | None = None,
        so_luong: int = 8,
    ) -> pd.DataFrame:
        """Chon nhom quoc gia dai dien (san luong lon, chuyen dich manh, hat nhan, hoa thach).

        Tham so:
            bang_quoc_gia: Bang ket qua tu so_sanh_quoc_gia; None tu dong tinh.
            so_luong: So quoc gia toi da can giu de so sanh/ve bieu do.

        Tra ve:
            DataFrame gom cac quoc gia tieu bieu, sap xep theo ty trong tai tao cuoi ky.

        Ngoai le:
            LoiDinhDangDuLieu: Khi so_luong <= 0.
        """
        if so_luong <= 0:
            raise LoiDinhDangDuLieu("so_luong phai la so nguyen duong.")
        bang = self.so_sanh_quoc_gia() if bang_quoc_gia is None else bang_quoc_gia
        if bang.empty:
            return bang

        tap_ma: list[str] = []
        # Lay nhom phat lon nhat, tang tai tao manh nhat, hat nhan cao nhat, hoa thach cao nhat
        cac_nhom = [
            bang.nlargest(3, "tong_san_luong_cuoi_twh"),
            bang.nlargest(2, "thay_doi_tai_tao_pp"),
            bang.nlargest(2, "tai_tao_cuoi_pct"),
            bang.nlargest(1, "hat_nhan_cuoi_pct"),
            bang.nlargest(2, "hoa_thach_cuoi_pct"),
        ]
        for nhom in cac_nhom:
            for ma in nhom["iso3"].tolist():
                if ma not in tap_ma:
                    tap_ma.append(ma)
                if len(tap_ma) >= so_luong:
                    break
            if len(tap_ma) >= so_luong:
                break

        ket_qua = bang[bang["iso3"].isin(tap_ma)].copy()
        return ket_qua.sort_values("tai_tao_cuoi_pct", ascending=False).reset_index(drop=True)

    def luu_ket_qua_bang(
        self,
        bang_nam: pd.DataFrame,
        bang_bien_dong: pd.DataFrame,
        bang_quoc_gia: pd.DataFrame,
        thu_muc_ra: str | Path | None = None,
    ) -> dict[str, Path]:
        """Luu cac bang thong ke xu huong theo nam ra dinh dang CSV.

        Tham so:
            bang_nam: Bang thong ke co cau theo nam.
            bang_bien_dong: Bang bien dong tung nam (YoY).
            bang_quoc_gia: Bang so sanh cac quoc gia dau ky - cuoi ky.
            thu_muc_ra: Thu muc dich; neu None se luu vao ket_qua/phan_tich_nam/.

        Tra ve:
            Tu dien anh xa ten bang voi duong dan tep CSV da luu.

        Ngoai le:
            LoiDuLieuRong: Khi co bang trong can luu.
        """
        cac_bang = {
            "co_cau_theo_nam": bang_nam,
            "bien_dong_theo_nam": bang_bien_dong,
            "so_sanh_quoc_gia": bang_quoc_gia,
        }
        for ten, bang in cac_bang.items():
            if bang.empty:
                raise LoiDuLieuRong(f"Khong the luu bang '{ten}' vi dang rong.")

        dich = self._thu_muc_ket_qua if thu_muc_ra is None else Path(thu_muc_ra)
        dich.mkdir(parents=True, exist_ok=True)

        duong_dan_ra: dict[str, Path] = {}
        for ten, bang in cac_bang.items():
            tep = dich / f"{ten}.csv"
            bang.round(4).to_csv(tep, index=False, encoding="utf-8")
            duong_dan_ra[ten] = tep

        NHAT_KY.info("Da luu %d bang phan tich theo nam tai '%s'.", len(duong_dan_ra), dich)
        return duong_dan_ra


def phan_tich_xu_huong_nam(
    df_nam: pd.DataFrame,
    cau_hinh: QuanLyCauHinh | dict[str, Any] | str | Path | None = None,
) -> dict[str, Any]:
    """Ham vo mong chay tron bo phan tich xu huong theo nam (khong ghi tep).

    Tham so:
        df_nam: Bang du lieu Ember Yearly da tinh ty trong tu Giai doan 2.
        cau_hinh: QuanLyCauHinh, dict, duong dan YAML hoac None.

    Tra ve:
        Tu dien gom bang_nam, tom_tat, bang_bien_dong, bang_quoc_gia, quoc_gia_tieu_bieu.

    Ngoai le:
        LoiDuLieuRong: Khi bang du lieu rong.
        LoiThieuCot: Khi thieu cot bat buoc.
        LoiDinhDangDuLieu: Khi du lieu hoac cau hinh sai dinh dang.
    """
    bo_pt = PhanTichXuHuongNam(df_nam=df_nam, cau_hinh=cau_hinh)
    bang_nam = bo_pt.thong_ke_co_cau_theo_nam()
    tom_tat = bo_pt.phan_tich_dich_chuyen_tai_tao_hoa_thach(bang_nam)
    bang_bien_dong = bo_pt.tim_bien_dong_chu_y(bang_nam)
    bang_quoc_gia = bo_pt.so_sanh_quoc_gia()
    tieu_bieu = bo_pt.chon_quoc_gia_tieu_bieu(bang_quoc_gia)
    return {
        "bang_nam": bang_nam,
        "tom_tat": tom_tat,
        "bang_bien_dong": bang_bien_dong,
        "bang_quoc_gia": bang_quoc_gia,
        "quoc_gia_tieu_bieu": tieu_bieu,
    }


def tong_hop(df: pd.DataFrame, theo: list[str]) -> pd.DataFrame:
    """Ham cong khai tong hop so lieu theo danh sach cot duoc chi dinh.

    Tham so:
        df: Bang du lieu dau vao (da lam sach hoac da tinh ty trong).
        theo: Danh sach ten cot dung de nhom.

    Tra ve:
        Bang moi, moi dong la mot nhom kem cac cot thong ke mo ta.

    Ngoai le:
        LoiDuLieuRong: Khi bang du lieu rong.
        LoiDinhDangDuLieu: Khi `theo` rong hoac khong phai danh sach.
        LoiThieuCot: Khi mot ten cot trong `theo` khong co trong df.
    """
    bo_tong_hop = TongHopDienGdp(config=DUONG_DAN_CAU_HINH_MAC_DINH)
    return bo_tong_hop.tong_hop_theo_cot(df=df, theo=theo)


def tra_loi_cau_hoi(df: pd.DataFrame) -> dict[str, object]:
    """Ham cong khai tra loi cau hoi nghien cuu tu bang du lieu da tong hop.

    Tham so:
        df: Bang du lieu cap quoc gia-nam da tinh ty trong (va gdp_tier neu co).

    Tra ve:
        Tu dien chua cac chi so chinh tra loi cau hoi phan tich.

    Ngoai le:
        LoiDuLieuRong: Khi bang du lieu rong.
        LoiThieuCot: Khi thieu cot bat buoc.
        LoiDinhDangDuLieu: Khi du lieu sai dinh dang hoac trung khoa.
    """
    bo_tong_hop = TongHopDienGdp(config=DUONG_DAN_CAU_HINH_MAC_DINH)
    return bo_tong_hop.tra_loi_cau_hoi(df=df)
