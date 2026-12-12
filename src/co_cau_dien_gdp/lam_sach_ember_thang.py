"""Lam sach va chuan hoa du lieu Ember Monthly theo cau hinh YAML."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from .cau_hinh import QuanLyCauHinh
from .lop_co_so import LoiDinhDangDuLieu, LoiDuLieuRong, LoiThieuCot
from .nap import BoNapEmberCsv

NHAT_KY = logging.getLogger(__name__)


def _lam_sach_chuoi(cot: pd.Series) -> pd.Series:
    """Cat khoang trang hai dau va doi chuoi rong thanh thieu (NA)."""
    sach = cot.where(cot.isna(), cot.astype(str).str.strip())
    return sach.where(sach != "", pd.NA)


def _chuan_hoa_iso3(cot_iso: pd.Series) -> pd.Series:
    """Viet hoa ma ISO3; giu ma dung 3 chu cai ASCII, con lai thanh NA."""
    sach = _lam_sach_chuoi(cot_iso)
    ket_qua = [
        gia_tri.upper()
        if pd.notna(gia_tri)
        and len(gia_tri) == 3
        and gia_tri.isascii()
        and gia_tri.isalpha()
        else pd.NA
        for gia_tri in sach
    ]
    return pd.Series(ket_qua, index=cot_iso.index, dtype="object")


class BoLamSachEmberThang:
    """Lam sach, chuan hoa va doi chieu du lieu Ember Monthly theo cau hinh YAML.

    Tham so:
        cau_hinh: Doi tuong QuanLyCauHinh hoac tu dien doc tu cau_hinh.yaml.

    Tra ve:
        Doi tuong BoLamSachEmberThang.

    Ngoai le:
        LoiDinhDangDuLieu: Khi cau hinh khong hop le hoac thieu tham so bat buoc.
    """

    def __init__(self, cau_hinh: QuanLyCauHinh | dict[str, Any]) -> None:
        """Khoi tao bo lam sach bang cach nhan toan bo tham so tu cau_hinh.yaml.

        Tham so:
            cau_hinh: Doi tuong QuanLyCauHinh hoac dict cau hinh YAML.

        Tra ve:
            Khong tra ve gia tri.

        Ngoai le:
            LoiDinhDangDuLieu: Khi cau hinh sai kieu hoac thieu tham so bat buoc.
        """
        if isinstance(cau_hinh, QuanLyCauHinh):
            self._quan_ly_cau_hinh: QuanLyCauHinh | None = cau_hinh
            du_lieu = cau_hinh.du_lieu
        elif isinstance(cau_hinh, dict):
            self._quan_ly_cau_hinh = None
            du_lieu = cau_hinh
        else:
            raise LoiDinhDangDuLieu("cau_hinh phai la QuanLyCauHinh hoac dict.")

        phan_tich = self._lay_muc_dict(du_lieu, "phan_tich")
        doc_cfg = self._lay_muc_dict(du_lieu, "doc_du_lieu")
        cot_cfg = self._lay_muc_dict(du_lieu, "cot")
        duong_dan_cfg = self._lay_muc_dict(du_lieu, "duong_dan")

        self._nam_dau, self._nam_cuoi = self._doc_khoang_nam(phan_tich)
        self._chuan_hoa_nguon = self._doc_bang_chuan_hoa_nguon(phan_tich)
        self._nguon_tong_hop_trung = self._doc_nguon_tong_hop_trung(phan_tich)
        self._bang_mua = self._doc_bang_mua(phan_tich)
        self._nguong_lech_twh = self._doc_nguong_lech(phan_tich)
        self._area_type_giu, self._chi_lay_nguon_thanh_phan = self._doc_tuy_chon_doc(
            doc_cfg
        )
        self._cot_bat_buoc = self._doc_danh_sach_cot(cot_cfg, "ember_thang_goc")
        self._cot_dau_ra = self._doc_danh_sach_cot(cot_cfg, "ember_thang_dau_ra")

        interim = duong_dan_cfg.get("interim")
        if not isinstance(interim, str) or not interim.strip():
            raise LoiDinhDangDuLieu("Thieu 'duong_dan.interim' trong cau hinh.")
        self._thu_muc_interim = Path(interim.strip())

        tep_cfg = du_lieu.get("tep_du_lieu", {})
        ten_tep_sach = (
            tep_cfg.get("ember_thang_sach", "ember_monthly_clean.csv")
            if isinstance(tep_cfg, dict)
            else "ember_monthly_clean.csv"
        )
        if not isinstance(ten_tep_sach, str) or not ten_tep_sach.strip():
            raise LoiDinhDangDuLieu(
                "Gia tri 'tep_du_lieu.ember_thang_sach' phai la chuoi khong rong."
            )
        self._ten_tep_sach = ten_tep_sach.strip()

        self._thong_ke_chi_tiet: dict[str, int] = {}
        self._bang_doi_chieu_gan_nhat = pd.DataFrame()

    @staticmethod
    def _lay_muc_dict(du_lieu: dict[str, Any], khoa: str) -> dict[str, Any]:
        """Lay mot muc bat buoc dang tu dien tu cau hinh YAML."""
        muc = du_lieu.get(khoa)
        if not isinstance(muc, dict):
            raise LoiDinhDangDuLieu(f"Thieu muc '{khoa}' hop le trong cau hinh.")
        return muc

    @staticmethod
    def _kiem_tra_so_nguyen(gia_tri: object, ten_tham_so: str) -> int:
        """Kiem tra gia tri cau hinh la so nguyen (khong phai bool)."""
        if isinstance(gia_tri, bool) or not isinstance(gia_tri, int):
            raise LoiDinhDangDuLieu(f"Gia tri '{ten_tham_so}' phai la so nguyen.")
        return gia_tri

    @classmethod
    def _doc_khoang_nam(cls, phan_tich: dict[str, Any]) -> tuple[int, int]:
        """Doc va kiem tra khoang nam phan tich theo thang."""
        if "nam_bat_dau_theo_thang" not in phan_tich:
            raise LoiDinhDangDuLieu(
                "Thieu 'phan_tich.nam_bat_dau_theo_thang' trong cau hinh."
            )
        if "nam_ket_thuc" not in phan_tich:
            raise LoiDinhDangDuLieu("Thieu 'phan_tich.nam_ket_thuc' trong cau hinh.")
        nam_dau = cls._kiem_tra_so_nguyen(
            phan_tich["nam_bat_dau_theo_thang"], "phan_tich.nam_bat_dau_theo_thang"
        )
        nam_cuoi = cls._kiem_tra_so_nguyen(
            phan_tich["nam_ket_thuc"], "phan_tich.nam_ket_thuc"
        )
        if nam_dau > nam_cuoi:
            raise LoiDinhDangDuLieu(
                f"Khoang nam khong hop le: {nam_dau} > {nam_cuoi}."
            )
        return nam_dau, nam_cuoi

    @staticmethod
    def _doc_bang_chuan_hoa_nguon(phan_tich: dict[str, Any]) -> dict[str, str]:
        """Doc bang anh xa ten nguon dien tu phan_tich.chuan_hoa_nguon."""
        bang_nguon = phan_tich.get("chuan_hoa_nguon")
        if not isinstance(bang_nguon, dict) or not bang_nguon:
            raise LoiDinhDangDuLieu(
                "Thieu muc 'phan_tich.chuan_hoa_nguon' trong cau hinh."
            )
        return {str(k).strip().lower(): str(v).strip() for k, v in bang_nguon.items()}

    @staticmethod
    def _doc_nguon_tong_hop_trung(
        phan_tich: dict[str, Any],
    ) -> dict[str, tuple[str, ...]]:
        """Doc quy tac nguon cha -> cac nguon con tu phan_tich.nguon_tong_hop_trung."""
        bang_trung = phan_tich.get("nguon_tong_hop_trung")
        if not isinstance(bang_trung, dict) or not bang_trung:
            raise LoiDinhDangDuLieu(
                "Thieu muc 'phan_tich.nguon_tong_hop_trung' trong cau hinh."
            )
        ket_qua: dict[str, tuple[str, ...]] = {}
        for cha, tap_con in bang_trung.items():
            if not isinstance(tap_con, list) or not tap_con:
                raise LoiDinhDangDuLieu(
                    f"Muc 'phan_tich.nguon_tong_hop_trung.{cha}' phai la danh sach "
                    "khong rong."
                )
            ket_qua[str(cha).strip().lower()] = tuple(
                str(con).strip().lower() for con in tap_con
            )
        return ket_qua

    @staticmethod
    def _doc_bang_mua(phan_tich: dict[str, Any]) -> dict[str, str]:
        """Doc bang anh xa thang -> mua tu phan_tich.mua."""
        bang_mua = phan_tich.get("mua")
        if not isinstance(bang_mua, dict) or not bang_mua:
            raise LoiDinhDangDuLieu("Thieu muc 'phan_tich.mua' trong cau hinh.")
        return {str(k).strip(): str(v).strip() for k, v in bang_mua.items()}

    @staticmethod
    def _doc_nguong_lech(phan_tich: dict[str, Any]) -> float:
        """Doc nguong sai so doi chieu tong san luong (TWh)."""
        nguong = phan_tich.get("nguong_lech_twh", 0.05)
        if isinstance(nguong, bool) or not isinstance(nguong, (int, float)):
            raise LoiDinhDangDuLieu(
                "Gia tri 'phan_tich.nguong_lech_twh' phai la so thuc khong am."
            )
        if float(nguong) < 0:
            raise LoiDinhDangDuLieu(
                "Gia tri 'phan_tich.nguong_lech_twh' phai lon hon hoac bang 0."
            )
        return float(nguong)

    @staticmethod
    def _doc_tuy_chon_doc(doc_cfg: dict[str, Any]) -> tuple[str, bool]:
        """Doc tham so loc vung va nguon thanh phan tu muc doc_du_lieu."""
        area_type = doc_cfg.get("ember_area_type_giu")
        if not isinstance(area_type, str) or not area_type.strip():
            raise LoiDinhDangDuLieu(
                "Thieu 'doc_du_lieu.ember_area_type_giu' trong cau hinh."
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
        return area_type.strip(), chi_lay_tp

    @staticmethod
    def _doc_danh_sach_cot(cot_cfg: dict[str, Any], khoa: str) -> list[str]:
        """Doc danh sach ten cot bat buoc tu muc cot trong cau hinh."""
        danh_sach = cot_cfg.get(khoa)
        if not isinstance(danh_sach, list) or not danh_sach:
            raise LoiDinhDangDuLieu(f"Thieu danh sach 'cot.{khoa}' trong cau hinh.")
        return [str(c).strip() for c in danh_sach]

    @classmethod
    def tu_tep_cau_hinh(
        cls,
        duong_dan: str | Path = "cau_hinh.yaml",
    ) -> BoLamSachEmberThang:
        """Tao BoLamSachEmberThang tu duong dan tep cau_hinh.yaml.

        Tham so:
            duong_dan: Duong dan toi tep cau_hinh.yaml.

        Tra ve:
            Doi tuong BoLamSachEmberThang.

        Ngoai le:
            CauHinhError: Khi tep cau hinh khong ton tai hoac sai cau truc.
            LoiDinhDangDuLieu: Khi tham so trong cau hinh thieu hoac sai kieu.
        """
        return cls(QuanLyCauHinh(duong_dan))

    @property
    def thong_ke_chi_tiet(self) -> dict[str, int]:
        """Tra ve ban sao thong ke chi tiet cua lan lam sach gan nhat.

        Tham so:
            Khong co tham so.

        Tra ve:
            Tu dien ghi so dong xu ly o tung buoc.

        Ngoai le:
            Khong phat ngoai le.
        """
        return dict(self._thong_ke_chi_tiet)

    @property
    def thong_ke_gan_nhat(self) -> dict[str, int]:
        """Tra ve ban sao thong ke chi tiet cua lan lam sach gan nhat.

        Tham so:
            Khong co tham so.

        Tra ve:
            Tu dien ghi so dong xu ly o tung buoc.

        Ngoai le:
            Khong phat ngoai le.
        """
        return dict(self._thong_ke_chi_tiet)

    @property
    def bang_doi_chieu_gan_nhat(self) -> pd.DataFrame:
        """Tra ve bang doi chieu Total generation voi tong cac nguon thanh phan.

        Tham so:
            Khong co tham so.

        Tra ve:
            Ban sao DataFrame doi chieu theo tung cap (iso3, date).

        Ngoai le:
            Khong phat ngoai le.
        """
        return self._bang_doi_chieu_gan_nhat.copy()

    def thong_ke(self) -> dict[str, int]:
        """Tra ve thong ke 4 nhom khuyet tat chuan theo yeu cau do an.

        Tham so:
            Khong co tham so.

        Tra ve:
            Dict gom 4 khoa: gia_tri_thieu, ban_ghi_trung, kieu_sai, danh_muc_chuan_hoa.

        Ngoai le:
            Khong phat ngoai le.
        """
        tk = self._thong_ke_chi_tiet
        return {
            "gia_tri_thieu": tk.get("gia_tri_thieu", 0),
            "ban_ghi_trung": tk.get("ban_ghi_trung", 0),
            "kieu_sai": tk.get("kieu_sai", 0),
            "danh_muc_chuan_hoa": tk.get("danh_muc_chuan_hoa", 0),
        }

    def __repr__(self) -> str:
        """Tra ve chuoi mo ta ngan gon BoLamSachEmberThang.

        Tham so:
            Khong co tham so.

        Tra ve:
            Chuoi ghi khoang nam loc cua bo lam sach.

        Ngoai le:
            Khong phat ngoai le.
        """
        return (
            f"BoLamSachEmberThang(nam_bat_dau={self._nam_dau}, "
            f"nam_ket_thuc={self._nam_cuoi})"
        )

    def __eq__(self, doi_tuong_khac: object) -> bool:
        """So sanh hai BoLamSachEmberThang theo cac tham so cau hinh chinh.

        Tham so:
            doi_tuong_khac: Doi tuong can so sanh.

        Tra ve:
            True neu cung lop va cung cau hinh loc/chuan hoa.

        Ngoai le:
            Khong phat ngoai le.
        """
        if type(self) is not type(doi_tuong_khac):
            return False
        return (
            self._nam_dau == doi_tuong_khac._nam_dau
            and self._nam_cuoi == doi_tuong_khac._nam_cuoi
            and self._area_type_giu == doi_tuong_khac._area_type_giu
            and self._chi_lay_nguon_thanh_phan
            == doi_tuong_khac._chi_lay_nguon_thanh_phan
            and self._chuan_hoa_nguon == doi_tuong_khac._chuan_hoa_nguon
            and self._nguon_tong_hop_trung == doi_tuong_khac._nguon_tong_hop_trung
            and self._bang_mua == doi_tuong_khac._bang_mua
        )

    def _chuan_hoa_bang_va_loc(
        self,
        df: pd.DataFrame,
        gioi_han_nam: bool,
        tk: dict[str, int],
    ) -> pd.DataFrame:
        """Kiem tra cot, ep kieu, loc cap quoc gia, bo thieu, loc nam va gan mua."""
        if df.empty:
            raise LoiDuLieuRong("Bang du lieu Ember Monthly dau vao bi rong.")

        cot_thieu = [c for c in self._cot_bat_buoc if c not in df.columns]
        if cot_thieu:
            raise LoiThieuCot(
                f"Bang Ember Monthly thieu cac cot bat buoc: {', '.join(cot_thieu)}."
            )

        iso_goc_chuoi = _lam_sach_chuoi(df["ISO 3 code"])
        iso_chuan = _chuan_hoa_iso3(df["ISO 3 code"])
        date_goc_chuoi = _lam_sach_chuoi(df["Date"])
        date_dt = pd.to_datetime(date_goc_chuoi, format="mixed", errors="coerce")
        gen_goc_chuoi = _lam_sach_chuoi(df["Generation (TWh)"])
        gen_so = pd.to_numeric(gen_goc_chuoi, errors="coerce")

        iso_sai = iso_goc_chuoi.notna() & iso_chuan.isna()
        date_sai = date_goc_chuoi.notna() & date_dt.isna()
        gen_sai = gen_goc_chuoi.notna() & gen_so.isna()
        tk["kieu_sai"] = int(iso_sai.sum() + date_sai.sum() + gen_sai.sum())

        if date_dt.isna().all():
            raise LoiDinhDangDuLieu("Cot 'Date' khong co gia tri ngay hop le nao.")
        if gen_so.isna().all():
            raise LoiDinhDangDuLieu(
                "Cot 'Generation (TWh)' toan gia tri thieu hoac sai kieu."
            )

        bang = pd.DataFrame(
            {
                "country": _lam_sach_chuoi(df["Area"]),
                "iso3": iso_chuan,
                "area_type": _lam_sach_chuoi(df["Area type"]),
                "source_goc": _lam_sach_chuoi(df["Electricity source"]),
                "is_aggregated": _lam_sach_chuoi(df["Is aggregated source"]),
                "date_dt": date_dt,
                "generation_twh": gen_so,
            }
        )

      
        la_quoc_gia = bang["area_type"] == self._area_type_giu
        tk["so_dong_khu_vuc_loai"] = int((~la_quoc_gia).sum())
        bang = bang[la_quoc_gia].copy()

       
        cot_kiem = ["country", "iso3", "date_dt", "source_goc", "generation_twh"]
        thieu = bang[cot_kiem].isna().any(axis=1)
        tk["gia_tri_thieu"] = int(thieu.sum())
        bang = bang[~thieu].copy()

        bang["date"] = bang["date_dt"].dt.strftime("%Y-%m-%d")
        bang["year"] = bang["date_dt"].dt.year.astype(int)
        bang["month"] = bang["date_dt"].dt.month.astype(int)

        if gioi_han_nam:
            trong_nam = (bang["year"] >= self._nam_dau) & (
                bang["year"] <= self._nam_cuoi
            )
            tk["so_dong_ngoai_khoang_nam"] = int((~trong_nam).sum())
            bang = bang[trong_nam].copy()
        else:
            tk["so_dong_ngoai_khoang_nam"] = 0

        bang["season"] = bang["month"].astype(str).map(self._bang_mua)
        if not bang.empty and bang["season"].isna().any():
            thang_thieu = sorted(
                bang.loc[bang["season"].isna(), "month"].unique().tolist()
            )
            raise LoiDinhDangDuLieu(
                f"Muc 'phan_tich.mua' thieu anh xa cho cac thang: {thang_thieu}."
            )
        return bang

    def _xu_ly_nguon_va_gop(
        self,
        bang: pd.DataFrame,
        tk: dict[str, int],
    ) -> pd.DataFrame:
        """Loc nguon thanh phan, loai trung, chuan hoa theo YAML va cong gop."""
        bang = bang.copy()
        bang["source_lower"] = bang["source_goc"].str.lower()
        tk["so_dong_nguon_tong_hop_bo"] = 0

        
        if self._chi_lay_nguon_thanh_phan:
            la_tong_hop = bang["is_aggregated"].str.lower().isin({"true", "1"})
         
            la_hard_coal = bang["source_lower"] == "hard coal"
            giu_thanh_phan = (~la_tong_hop) | la_hard_coal
            tk["so_dong_nguon_tong_hop_bo"] += int((~giu_thanh_phan).sum())
            bang = bang[giu_thanh_phan].copy()

        
        trung = bang.duplicated(subset=["iso3", "date", "source_lower"], keep="first")
        tk["ban_ghi_trung"] = int(trung.sum())
        bang = bang[~trung].copy()

        
        trong_yaml = bang["source_lower"].isin(self._chuan_hoa_nguon)
        tk["so_dong_nguon_tong_hop_bo"] += int((~trong_yaml).sum())
        bang = bang[trong_yaml].copy()

        
        giu_dong = [True] * len(bang)
        cac_cap = list(zip(bang["iso3"], bang["date"]))
        for cha, tap_con in self._nguon_tong_hop_trung.items():
            con = bang[bang["source_lower"].isin(tap_con)]
            if con.empty:
                continue
            cap_co_con = set(zip(con["iso3"], con["date"]))
            for i, (nguon, cap) in enumerate(zip(bang["source_lower"], cac_cap)):
                if nguon == cha and cap in cap_co_con:
                    giu_dong[i] = False
        tk["so_dong_nguon_tong_hop_bo"] += giu_dong.count(False)
        bang = bang.loc[pd.Series(giu_dong, index=bang.index, dtype=bool)].copy()


        bang["source"] = bang["source_lower"].map(self._chuan_hoa_nguon)
        tk["danh_muc_chuan_hoa"] = int((bang["source"] != bang["source_goc"]).sum())

        la_net_imports = bang["source"] == "net_imports"
        la_am = bang["generation_twh"] < 0
        tk["so_dong_net_imports_am_giu"] = int((la_am & la_net_imports).sum())
        am_bat_thuong = la_am & (~la_net_imports)
        tk["so_dong_phat_am_loai"] = int(am_bat_thuong.sum())
        if tk["so_dong_phat_am_loai"] > 0:
            NHAT_KY.warning(
                "Loai %d dong san luong am bat thuong (khong phai net_imports).",
                tk["so_dong_phat_am_loai"],
            )
        bang = bang[~am_bat_thuong].copy()

        
        cot_nhom = ["country", "iso3", "date", "year", "month", "season", "source"]
        ket_qua = (
            bang.groupby(cot_nhom, as_index=False)["generation_twh"]
            .sum()
            .sort_values(["iso3", "date", "source"])
            .reset_index(drop=True)
        )
        ket_qua["generation_twh"] = ket_qua["generation_twh"].round(6)
        cot_thieu_ra = [c for c in self._cot_dau_ra if c not in ket_qua.columns]
        if cot_thieu_ra:
            raise LoiThieuCot(
                f"Bang dau ra thieu cac cot theo cau hinh: {', '.join(cot_thieu_ra)}."
            )
        return ket_qua[self._cot_dau_ra]

    def kiem_tra_nhat_quan(
        self,
        df_tho: pd.DataFrame,
        df_sach: pd.DataFrame,
        nguong_lech_twh: float | None = None,
    ) -> pd.DataFrame:
        """Doi chieu Total generation goc voi tong cac nguon phat thanh phan.

        Tham so:
            df_tho: Bang du lieu Ember Monthly tho (co dong Total generation).
            df_sach: Bang du lieu da lam sach gom cac nguon thanh phan.
            nguong_lech_twh: Nguong sai so cho phep (TWh); neu None lay tu cau hinh.

        Tra ve:
            Bang DataFrame doi chieu theo tung cap (iso3, date).

        Ngoai le:
            Khong phat ngoai le neu khong co dong Total generation de doi chieu.
        """
        nguong = (
            self._nguong_lech_twh
            if nguong_lech_twh is None
            else float(nguong_lech_twh)
        )
        cot_ket_qua = [
            "iso3",
            "date",
            "total_generation_twh",
            "tong_thanh_phan_twh",
            "chenh_lech_twh",
            "khop",
        ]
        cot_can = {
            "ISO 3 code",
            "Date",
            "Area type",
            "Electricity source",
            "Generation (TWh)",
        }
        if not cot_can.issubset(df_tho.columns) or df_sach.empty:
            return pd.DataFrame(columns=cot_ket_qua)

        nguon_tho = _lam_sach_chuoi(df_tho["Electricity source"]).str.lower()
        khu_vuc_tho = _lam_sach_chuoi(df_tho["Area type"])
        la_tong = (khu_vuc_tho == self._area_type_giu) & (
            nguon_tho == "total generation"
        )

        ngay_tong = pd.to_datetime(
            _lam_sach_chuoi(df_tho.loc[la_tong, "Date"]),
            format="mixed",
            errors="coerce",
        )
        bang_tong = pd.DataFrame(
            {
                "iso3": _chuan_hoa_iso3(df_tho.loc[la_tong, "ISO 3 code"]),
                "date": ngay_tong.dt.strftime("%Y-%m-%d"),
                "total_generation_twh": pd.to_numeric(
                    df_tho.loc[la_tong, "Generation (TWh)"], errors="coerce"
                ),
            }
        ).dropna()
        if bang_tong.empty:
            return pd.DataFrame(columns=cot_ket_qua)

        bang_tong = bang_tong.drop_duplicates(subset=["iso3", "date"])

        # Khong tinh net_imports vao tong san luong phat dien noi dia
        thanh_phan = df_sach[df_sach["source"] != "net_imports"]
        tong_tp = (
            thanh_phan.groupby(["iso3", "date"], as_index=False)["generation_twh"]
            .sum()
            .rename(columns={"generation_twh": "tong_thanh_phan_twh"})
        )

        doi_chieu = bang_tong.merge(tong_tp, on=["iso3", "date"], how="inner")
        doi_chieu["chenh_lech_twh"] = (
            doi_chieu["total_generation_twh"] - doi_chieu["tong_thanh_phan_twh"]
        ).abs().round(6)
        doi_chieu["khop"] = doi_chieu["chenh_lech_twh"] <= nguong
        return doi_chieu.sort_values(["iso3", "date"]).reset_index(drop=True)

    def lam_sach(
        self,
        df: pd.DataFrame,
        gioi_han_nam: bool = True,
    ) -> pd.DataFrame:
        """Lam sach bang du lieu Ember Monthly va tra ve DataFrame moi (khong ghi tep).

        Tham so:
            df: Bang du lieu Ember Monthly tho doc tu CSV.
            gioi_han_nam: Neu True se loc trong khoang nam cau hinh theo thang.

        Tra ve:
            Bang sach voi cac cot theo 'cot.ember_thang_dau_ra' trong cau_hinh.yaml.

        Ngoai le:
            LoiDuLieuRong: Khi bang dau vao rong hoac het du lieu sau loc.
            LoiThieuCot: Khi thieu cot bat buoc.
            LoiDinhDangDuLieu: Khi cot Date hoac Generation (TWh) toan gia tri sai.
        """
        tk: dict[str, int] = {"so_dong_vao": int(len(df))}
        bang = self._chuan_hoa_bang_va_loc(df, gioi_han_nam, tk)
        ket_qua = self._xu_ly_nguon_va_gop(bang, tk)
        if ket_qua.empty:
            raise LoiDuLieuRong("Khong con ban ghi hop le nao sau khi lam sach.")

        doi_chieu = self.kiem_tra_nhat_quan(df, ket_qua)
        tk["so_cap_doi_chieu"] = int(len(doi_chieu))
        tk["so_cap_khong_khop"] = (
            int((~doi_chieu["khop"]).sum()) if not doi_chieu.empty else 0
        )
        tk["so_dong_ra"] = int(len(ket_qua))
        self._thong_ke_chi_tiet = tk
        self._bang_doi_chieu_gan_nhat = doi_chieu

        NHAT_KY.info(
            "Lam sach Ember Monthly xong: vao=%d, ra=%d, doi_chieu_khong_khop=%d/%d.",
            tk["so_dong_vao"],
            tk["so_dong_ra"],
            tk["so_cap_khong_khop"],
            tk["so_cap_doi_chieu"],
        )
        return ket_qua

    def luu_du_lieu(
        self,
        df_sach: pd.DataFrame,
        duong_dan_ra: str | Path | None = None,
    ) -> Path:
        """Luu bang Ember Monthly sach ra tep CSV trong thu muc interim theo cau hinh.

        Tham so:
            df_sach: Bang du lieu da lam sach.
            duong_dan_ra: Duong dan tep dich; neu None se luu vao thu muc interim.

        Tra ve:
            Doi tuong Path tro toi tep CSV vua luu.

        Ngoai le:
            LoiDuLieuRong: Khi bang du lieu can luu bi rong.
            LoiThieuCot: Khi bang thieu cot chuan dau ra theo cau hinh.
        """
        if df_sach.empty:
            raise LoiDuLieuRong("Khong the luu bang Ember Monthly sach bi rong.")
        cot_thieu = [c for c in self._cot_dau_ra if c not in df_sach.columns]
        if cot_thieu:
            raise LoiThieuCot(
                f"Bang dau ra thieu cac cot chuan: {', '.join(cot_thieu)}."
            )

        if duong_dan_ra is None:
            thu_muc_interim = (
                self._quan_ly_cau_hinh.duong_dan("interim")
                if self._quan_ly_cau_hinh is not None
                else self._thu_muc_interim
            )
            dich = Path(thu_muc_interim) / self._ten_tep_sach
        else:
            dich = Path(duong_dan_ra)

        dich.parent.mkdir(parents=True, exist_ok=True)
        df_sach.to_csv(dich, index=False, encoding="utf-8")
        NHAT_KY.info(
            "Da luu du lieu Ember Monthly sach tai '%s' (%d dong).",
            dich,
            len(df_sach),
        )
        return dich


def lam_sach_ember_thang(
    df: pd.DataFrame,
    cau_hinh: QuanLyCauHinh | dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Ham vo mong lam sach du lieu Ember Monthly theo cau hinh YAML.

    Tham so:
        df: Bang du lieu Ember Monthly tho.
        cau_hinh: Doi tuong QuanLyCauHinh hoac dict; neu None se doc cau_hinh.yaml.

    Tra ve:
        Bang du lieu Ember Monthly da lam sach va chuan hoa.

    Ngoai le:
        LoiDuLieuRong: Khi bang rong hoac khong con du lieu sau loc.
        LoiThieuCot: Khi thieu cot bat buoc.
        LoiDinhDangDuLieu: Khi du lieu hoac cau hinh sai dinh dang.
    """
    bo_lam_sach = (
        BoLamSachEmberThang.tu_tep_cau_hinh()
        if cau_hinh is None
        else BoLamSachEmberThang(cau_hinh)
    )
    return bo_lam_sach.lam_sach(df)


def chay_lam_sach_ember_thang(
    duong_dan_cau_hinh: str | Path = "cau_hinh.yaml",
) -> Path:
    """Doc cau hinh, nap du lieu Ember Monthly tho, lam sach va luu ra interim.

    Tham so:
        duong_dan_cau_hinh: Duong dan toi tep cau_hinh.yaml.

    Tra ve:
        Doi tuong Path tro toi tep CSV sach da luu trong thu muc interim.

    Ngoai le:
        CauHinhError: Khi tep cau hinh khong hop le.
        LoiDinhDangDuLieu: Khi thieu cau hinh duong dan/tep du lieu.
        LoiDuLieuRong: Khi du lieu rong.
        LoiThieuCot: Khi thieu cot bat buoc.
    """
    NHAT_KY.info(
        "Doc cau hinh tu '%s' de chay lam sach Ember Monthly.", duong_dan_cau_hinh
    )
    ql = QuanLyCauHinh(duong_dan_cau_hinh)
    bo_nap = BoNapEmberCsv.tu_cau_hinh(
        ql.du_lieu, khoa_duong_dan="san_luong_dien_theo_thang"
    )
    NHAT_KY.info("Nap du lieu Ember Monthly tho tu '%s'.", bo_nap.duong_dan)
    df_tho = bo_nap.nap()

    bo_lam_sach = BoLamSachEmberThang(cau_hinh=ql)
    df_sach = bo_lam_sach.lam_sach(df_tho)
    return bo_lam_sach.luu_du_lieu(df_sach)