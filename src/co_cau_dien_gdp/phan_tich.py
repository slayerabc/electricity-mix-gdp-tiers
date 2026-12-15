"""Lop tong hop san luong dien theo nam, theo mua, tinh ty trong, ghep GDP
va doi chieu Monthly - Yearly.

Quy uoc: phan phu thuoc cau hinh/trang thai nam trong TongHopDienGdp; cac ham thuan
(tinh_tong, chia_phan_tram, tinh_chenh_lech, thong_ke_chenh_lech) la ham cap module.
"""

from __future__ import annotations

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
