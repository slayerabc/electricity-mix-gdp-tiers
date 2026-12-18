"""Cac lop va ham lam sach du lieu cho Ember Yearly, Ember Monthly va World Bank."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from .cau_hinh import QuanLyCauHinh
from .lop_co_so import (
    BoLamSachCoSo,
    LoiDinhDangDuLieu,
    LoiDuLieuRong,
    LoiThieuCot,
)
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


class BoLamSachEmberNam(BoLamSachCoSo):
    """Lam sach, chuan hoa va doi chieu du lieu Ember Yearly theo cau_hinh.yaml.

    Tham so:
        cau_hinh: Doi tuong QuanLyCauHinh hoac tu dien doc tu cau_hinh.yaml.

    Tra ve:
        Doi tuong BoLamSachEmberNam.

    Ngoai le:
        LoiDinhDangDuLieu: Khi cau hinh khong hop le hoac thieu tham so bat buoc.
    """

    def __init__(self, cau_hinh: QuanLyCauHinh | dict[str, Any]) -> None:
        """Khoi tao bo lam sach Ember Yearly tu toan bo tham so trong cau_hinh.yaml.

        Tham so:
            cau_hinh: Doi tuong QuanLyCauHinh hoac dict cau hinh YAML.

        Tra ve:
            Khong tra ve gia tri.

        Ngoai le:
            LoiDinhDangDuLieu: Khi cau hinh sai kieu hoac thieu khoa bat buoc.
        """
        super().__init__(cau_hinh)
        du_lieu = self._du_lieu_cau_hinh

        phan_tich = self._lay_muc_dict(du_lieu, "phan_tich")
        doc_cfg = self._lay_muc_dict(du_lieu, "doc_du_lieu")
        cot_cfg = self._lay_muc_dict(du_lieu, "cot")
        tep_cfg = self._lay_muc_dict(du_lieu, "tep_du_lieu")

        self._nam_dau, self._nam_cuoi = self._doc_khoang_nam(phan_tich, "nam_bat_dau")
        self._chuan_hoa_nguon = self._doc_bang_chuan_hoa_nguon(phan_tich)
        self._nguon_tong_hop_trung = self._doc_nguon_tong_hop_trung(phan_tich)
        if "nguong_lech_twh" not in phan_tich:
            raise LoiDinhDangDuLieu(
                "Thieu 'phan_tich.nguong_lech_twh' trong cau hinh."
            )
        self._nguong_lech_twh = self._kiem_tra_so_thuc_khong_am(
            phan_tich["nguong_lech_twh"], "phan_tich.nguong_lech_twh"
        )

        self._area_type_giu = self._doc_chuoi_khong_rong(
            doc_cfg, "ember_area_type_giu", "doc_du_lieu.ember_area_type_giu"
        )
        self._cot_bat_buoc = self._doc_danh_sach_chuoi(
            cot_cfg, "ember_nam_goc", "cot.ember_nam_goc"
        )
        self._cot_dau_ra = self._doc_danh_sach_chuoi(
            cot_cfg, "ember_nam_dau_ra", "cot.ember_nam_dau_ra"
        )
        self._ten_tep_sach = self._doc_chuoi_khong_rong(
            tep_cfg, "ember_nam_sach", "tep_du_lieu.ember_nam_sach"
        )
        self._ten_bo_du_lieu = "Ember Yearly"
        self._bang_doi_chieu_gan_nhat = pd.DataFrame()

    @property
    def bang_doi_chieu_gan_nhat(self) -> pd.DataFrame:
        """Tra ve bang doi chieu Total generation voi tong cac nguon thanh phan.

        Tham so:
            Khong co tham so.

        Tra ve:
            Ban sao DataFrame doi chieu theo tung cap (iso3, year).

        Ngoai le:
            Khong phat ngoai le.
        """
        return self._bang_doi_chieu_gan_nhat.copy()

    def __repr__(self) -> str:
        """Tra ve chuoi mo ta ngan gon BoLamSachEmberNam.

        Tham so:
            Khong co tham so.

        Tra ve:
            Chuoi ghi khoang nam loc cua bo lam sach.

        Ngoai le:
            Khong phat ngoai le.
        """
        return (
            f"BoLamSachEmberNam(nam_bat_dau={self._nam_dau}, "
            f"nam_ket_thuc={self._nam_cuoi})"
        )

    def __eq__(self, doi_tuong_khac: object) -> bool:
        """So sanh hai BoLamSachEmberNam theo cac tham so cau hinh chinh.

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
            and self._chuan_hoa_nguon == doi_tuong_khac._chuan_hoa_nguon
            and self._nguon_tong_hop_trung == doi_tuong_khac._nguon_tong_hop_trung
            and self._nguong_lech_twh == doi_tuong_khac._nguong_lech_twh
        )

    def _chuan_hoa_bang_va_loc(
        self,
        df: pd.DataFrame,
        gioi_han_nam: bool,
        tk: dict[str, int],
    ) -> pd.DataFrame:
        """Kiem tra cot, ep kieu, loc cap quoc gia, bo thieu va loc khoang nam."""
        if df.empty:
            raise LoiDuLieuRong("Bang du lieu Ember Yearly dau vao bi rong.")

        cot_thieu = [c for c in self._cot_bat_buoc if c not in df.columns]
        if cot_thieu:
            raise LoiThieuCot(
                f"Bang Ember Yearly thieu cac cot bat buoc: {', '.join(cot_thieu)}."
            )

        iso_goc = _lam_sach_chuoi(df["ISO 3 code"])
        iso_chuan = _chuan_hoa_iso3(df["ISO 3 code"])
        year_goc = _lam_sach_chuoi(df["Year"])
        year_so = pd.to_numeric(year_goc, errors="coerce")
        year_so[year_so.notna() & (year_so % 1 != 0)] = pd.NA
        gen_goc = _lam_sach_chuoi(df["Generation (TWh)"])
        gen_so = pd.to_numeric(gen_goc, errors="coerce")

        iso_sai = iso_goc.notna() & iso_chuan.isna()
        year_sai = year_goc.notna() & year_so.isna()
        gen_sai = gen_goc.notna() & gen_so.isna()
        tk["kieu_sai"] = int(iso_sai.sum() + year_sai.sum() + gen_sai.sum())

        if year_so.isna().all():
            raise LoiDinhDangDuLieu("Cot 'Year' khong co gia tri nam hop le nao.")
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
                "year": year_so,
                "generation_twh": gen_so,
            }
        )

        # Giu dung dong cap quoc gia theo doc_du_lieu.ember_area_type_giu
        la_quoc_gia = bang["area_type"] == self._area_type_giu
        tk["so_dong_khu_vuc_loai"] = int((~la_quoc_gia).sum())
        bang = bang[la_quoc_gia].copy()

        # Loai dong thieu bat ky cot bat buoc nao
        cot_kiem = ["country", "iso3", "year", "source_goc", "generation_twh"]
        thieu = bang[cot_kiem].isna().any(axis=1)
        tk["gia_tri_thieu"] = int(thieu.sum())
        bang = bang[~thieu].copy()
        bang["year"] = bang["year"].astype(int)

        if gioi_han_nam:
            trong_nam = (bang["year"] >= self._nam_dau) & (
                bang["year"] <= self._nam_cuoi
            )
            tk["so_dong_ngoai_khoang_nam"] = int((~trong_nam).sum())
            bang = bang[trong_nam].copy()
        else:
            tk["so_dong_ngoai_khoang_nam"] = 0
        return bang

    def _xu_ly_nguon_va_gop(
        self,
        bang: pd.DataFrame,
        tk: dict[str, int],
    ) -> pd.DataFrame:
        """Loai trung, chuan hoa ten nguon theo YAML, xu ly so am va cong gop."""
        bang = bang.copy()
        bang["source_lower"] = bang["source_goc"].str.lower()

        # 1. Loai ban ghi trung khoa goc (iso3, year, source_lower)
        trung = bang.duplicated(subset=["iso3", "year", "source_lower"], keep="first")
        tk["ban_ghi_trung"] = int(trung.sum())
        bang = bang[~trung].copy()

        # 2. Chi giu nguon co trong phan_tich.chuan_hoa_nguon cua cau_hinh.yaml
        trong_yaml = bang["source_lower"].isin(self._chuan_hoa_nguon)
        tk["so_dong_nguon_tong_hop_bo"] = int((~trong_yaml).sum())
        bang = bang[trong_yaml].copy()

        # 3. Bo nguon cha neu (iso3, year) da co nguon con (doc tu cau_hinh.yaml)
        giu_dong = [True] * len(bang)
        cac_cap = list(zip(bang["iso3"], bang["year"]))
        for cha, tap_con in self._nguon_tong_hop_trung.items():
            con = bang[bang["source_lower"].isin(tap_con)]
            if con.empty:
                continue
            cap_co_con = set(zip(con["iso3"], con["year"]))
            for i, (nguon, cap) in enumerate(zip(bang["source_lower"], cac_cap)):
                if nguon == cha and cap in cap_co_con:
                    giu_dong[i] = False
        tk["so_dong_nguon_tong_hop_bo"] += giu_dong.count(False)
        bang = bang.loc[pd.Series(giu_dong, index=bang.index, dtype=bool)].copy()

        # 4. Doi ten nguon theo YAML va xu ly gia tri am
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

        # 5. Cong gop cac nguon con cung ten chuan (vd Onshore + Offshore -> wind)
        ket_qua = (
            bang.groupby(["country", "iso3", "year", "source"], as_index=False)[
                "generation_twh"
            ]
            .sum()
            .sort_values(["iso3", "year", "source"])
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
            df_tho: Bang du lieu Ember Yearly tho (co dong Total generation).
            df_sach: Bang du lieu da lam sach gom cac nguon thanh phan.
            nguong_lech_twh: Nguong sai so cho phep (TWh); neu None lay tu cau hinh.

        Tra ve:
            Bang DataFrame doi chieu theo tung cap (iso3, year).

        Ngoai le:
            Khong phat ngoai le neu khong co dong Total generation de doi chieu.
        """
        nguong = (
            self._nguong_lech_twh
            if nguong_lech_twh is None
            else self._kiem_tra_so_thuc_khong_am(nguong_lech_twh, "nguong_lech_twh")
        )
        cot_ket_qua = [
            "iso3",
            "year",
            "total_generation_twh",
            "tong_thanh_phan_twh",
            "chenh_lech_twh",
            "khop",
        ]
        cot_can = {
            "ISO 3 code",
            "Year",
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

        bang_tong = pd.DataFrame(
            {
                "iso3": _chuan_hoa_iso3(df_tho.loc[la_tong, "ISO 3 code"]),
                "year": pd.to_numeric(df_tho.loc[la_tong, "Year"], errors="coerce"),
                "total_generation_twh": pd.to_numeric(
                    df_tho.loc[la_tong, "Generation (TWh)"], errors="coerce"
                ),
            }
        ).dropna()
        if bang_tong.empty:
            return pd.DataFrame(columns=cot_ket_qua)

        bang_tong["year"] = bang_tong["year"].astype(int)
        bang_tong = bang_tong.drop_duplicates(subset=["iso3", "year"])

        # Khong tinh net_imports vao tong san luong phat dien noi dia
        thanh_phan = df_sach[df_sach["source"] != "net_imports"]
        tong_tp = (
            thanh_phan.groupby(["iso3", "year"], as_index=False)["generation_twh"]
            .sum()
            .rename(columns={"generation_twh": "tong_thanh_phan_twh"})
        )

        doi_chieu = bang_tong.merge(tong_tp, on=["iso3", "year"], how="inner")
        doi_chieu["chenh_lech_twh"] = (
            doi_chieu["total_generation_twh"] - doi_chieu["tong_thanh_phan_twh"]
        ).abs().round(6)
        doi_chieu["khop"] = doi_chieu["chenh_lech_twh"] <= nguong
        return doi_chieu.sort_values(["iso3", "year"]).reset_index(drop=True)

    def lam_sach(
        self,
        df: pd.DataFrame,
        gioi_han_nam: bool = True,
    ) -> pd.DataFrame:
        """Lam sach bang du lieu Ember Yearly va tra ve DataFrame moi (khong ghi tep).

        Tham so:
            df: Bang du lieu Ember Yearly tho doc tu CSV.
            gioi_han_nam: Neu True se loc trong khoang nam cau hinh.

        Tra ve:
            Bang sach voi cac cot theo 'cot.ember_nam_dau_ra' trong cau_hinh.yaml.

        Ngoai le:
            LoiDuLieuRong: Khi bang dau vao rong hoac het du lieu sau loc.
            LoiThieuCot: Khi thieu cot bat buoc.
            LoiDinhDangDuLieu: Khi cot Year hoac Generation (TWh) toan gia tri sai.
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
            "Lam sach Ember Yearly xong: vao=%d, ra=%d, doi_chieu_khong_khop=%d/%d.",
            tk["so_dong_vao"],
            tk["so_dong_ra"],
            tk["so_cap_khong_khop"],
            tk["so_cap_doi_chieu"],
        )
        return ket_qua


class BoLamSachEmberThang(BoLamSachCoSo):
    """Lam sach, chuan hoa va doi chieu du lieu Ember Monthly theo cau_hinh.yaml.

    Tham so:
        cau_hinh: Doi tuong QuanLyCauHinh hoac tu dien doc tu cau_hinh.yaml.

    Tra ve:
        Doi tuong BoLamSachEmberThang.

    Ngoai le:
        LoiDinhDangDuLieu: Khi cau hinh khong hop le hoac thieu tham so bat buoc.
    """

    def __init__(self, cau_hinh: QuanLyCauHinh | dict[str, Any]) -> None:
        """Khoi tao bo lam sach Ember Monthly tu toan bo tham so trong cau_hinh.yaml.

        Tham so:
            cau_hinh: Doi tuong QuanLyCauHinh hoac dict cau hinh YAML.

        Tra ve:
            Khong tra ve gia tri.

        Ngoai le:
            LoiDinhDangDuLieu: Khi cau hinh sai kieu hoac thieu khoa bat buoc.
        """
        super().__init__(cau_hinh)
        du_lieu = self._du_lieu_cau_hinh

        phan_tich = self._lay_muc_dict(du_lieu, "phan_tich")
        doc_cfg = self._lay_muc_dict(du_lieu, "doc_du_lieu")
        cot_cfg = self._lay_muc_dict(du_lieu, "cot")
        tep_cfg = self._lay_muc_dict(du_lieu, "tep_du_lieu")

        self._nam_dau, self._nam_cuoi = self._doc_khoang_nam(
            phan_tich, "nam_bat_dau_theo_thang"
        )
        self._chuan_hoa_nguon = self._doc_bang_chuan_hoa_nguon(phan_tich)
        self._nguon_tong_hop_trung = self._doc_nguon_tong_hop_trung(phan_tich)
        self._bang_mua = self._doc_bang_mua(phan_tich)

        if "nguong_lech_twh" not in phan_tich:
            raise LoiDinhDangDuLieu(
                "Thieu 'phan_tich.nguong_lech_twh' trong cau hinh."
            )
        self._nguong_lech_twh = self._kiem_tra_so_thuc_khong_am(
            phan_tich["nguong_lech_twh"], "phan_tich.nguong_lech_twh"
        )

        self._area_type_giu = self._doc_chuoi_khong_rong(
            doc_cfg, "ember_area_type_giu", "doc_du_lieu.ember_area_type_giu"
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
        self._chi_lay_nguon_thanh_phan = chi_lay_tp

        self._cot_bat_buoc = self._doc_danh_sach_chuoi(
            cot_cfg, "ember_thang_goc", "cot.ember_thang_goc"
        )
        self._cot_dau_ra = self._doc_danh_sach_chuoi(
            cot_cfg, "ember_thang_dau_ra", "cot.ember_thang_dau_ra"
        )
        self._ten_tep_sach = self._doc_chuoi_khong_rong(
            tep_cfg, "ember_thang_sach", "tep_du_lieu.ember_thang_sach"
        )
        self._ten_bo_du_lieu = "Ember Monthly"
        self._bang_doi_chieu_gan_nhat = pd.DataFrame()

    @staticmethod
    def _doc_bang_mua(phan_tich: dict[str, Any]) -> dict[str, str]:
        """Doc bang anh xa thang -> mua tu phan_tich.mua."""
        bang_mua = phan_tich.get("mua")
        if not isinstance(bang_mua, dict) or not bang_mua:
            raise LoiDinhDangDuLieu("Thieu muc 'phan_tich.mua' trong cau hinh.")
        return {str(k).strip(): str(v).strip() for k, v in bang_mua.items()}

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
            and self._nguong_lech_twh == doi_tuong_khac._nguong_lech_twh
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

        # Giu dung dong cap quoc gia theo doc_du_lieu.ember_area_type_giu
        la_quoc_gia = bang["area_type"] == self._area_type_giu
        tk["so_dong_khu_vuc_loai"] = int((~la_quoc_gia).sum())
        bang = bang[la_quoc_gia].copy()

        # Loai dong thieu bat ky cot bat buoc nao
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

        # 1. Loc nguon thanh phan theo doc_du_lieu.ember_chi_lay_nguon_thanh_phan
        if self._chi_lay_nguon_thanh_phan:
            la_tong_hop = bang["is_aggregated"].str.lower().isin({"true", "1"})
            # Ember gan Hard coal la Is aggregated=True, giu lai de khong mat than da
            la_hard_coal = bang["source_lower"] == "hard coal"
            giu_thanh_phan = (~la_tong_hop) | la_hard_coal
            tk["so_dong_nguon_tong_hop_bo"] += int((~giu_thanh_phan).sum())
            bang = bang[giu_thanh_phan].copy()

        # 2. Loai ban ghi trung khoa goc (iso3, date, source_lower)
        trung = bang.duplicated(subset=["iso3", "date", "source_lower"], keep="first")
        tk["ban_ghi_trung"] = int(trung.sum())
        bang = bang[~trung].copy()

        # 3. Chi giu nguon co trong phan_tich.chuan_hoa_nguon cua cau_hinh.yaml
        trong_yaml = bang["source_lower"].isin(self._chuan_hoa_nguon)
        tk["so_dong_nguon_tong_hop_bo"] += int((~trong_yaml).sum())
        bang = bang[trong_yaml].copy()

        # 4. Bo nguon cha neu (iso3, date) da co nguon con (doc tu cau_hinh.yaml)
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

        # 5. Doi ten nguon theo YAML va xu ly gia tri am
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

        # 6. Cong gop cac nguon con cung ten chuan (vd Onshore + Offshore -> wind)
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
            else self._kiem_tra_so_thuc_khong_am(nguong_lech_twh, "nguong_lech_twh")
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


class BoLamSachWorldBank(BoLamSachCoSo):
    """Lam sach, chuan hoa va phan tang GDP PPP World Bank theo cau_hinh.yaml.

    Tham so:
        cau_hinh: Doi tuong QuanLyCauHinh hoac tu dien doc tu cau_hinh.yaml.

    Tra ve:
        Doi tuong BoLamSachWorldBank.

    Ngoai le:
        LoiDinhDangDuLieu: Khi cau hinh sai kieu hoac thieu tham so bat buoc.
    """

    def __init__(self, cau_hinh: QuanLyCauHinh | dict[str, Any]) -> None:
        """Khoi tao bo lam sach World Bank tu toan bo tham so trong cau_hinh.yaml.

        Tham so:
            cau_hinh: Doi tuong QuanLyCauHinh hoac dict cau hinh YAML.

        Tra ve:
            Khong tra ve gia tri.

        Ngoai le:
            LoiDinhDangDuLieu: Khi cau hinh khong hop le hoac thieu tham so bat buoc.
        """
        super().__init__(cau_hinh)
        du_lieu = self._du_lieu_cau_hinh

        phan_tich = self._lay_muc_dict(du_lieu, "phan_tich")
        wb_cfg = self._lay_muc_dict(du_lieu, "world_bank_api")
        cot_cfg = self._lay_muc_dict(du_lieu, "cot")
        tep_cfg = self._lay_muc_dict(du_lieu, "tep_du_lieu")

        self._nam_dau, self._nam_cuoi = self._doc_khoang_nam(phan_tich, "nam_bat_dau")
        if "iqr_he_so" not in phan_tich:
            raise LoiDinhDangDuLieu("Thieu 'phan_tich.iqr_he_so' trong cau hinh.")
        self._iqr_he_so = self._kiem_tra_so_thuc_khong_am(
            phan_tich["iqr_he_so"], "phan_tich.iqr_he_so"
        )

        self._chi_so = self._doc_chuoi_khong_rong(
            wb_cfg, "chi_so", "world_bank_api.chi_so"
        )
        self._cot_bat_buoc = self._doc_danh_sach_chuoi(
            wb_cfg, "cot_bat_buoc", "world_bank_api.cot_bat_buoc"
        )

        self._phuong_phap_nhom, self._so_nhom, self._nhan_nhom_gdp = (
            self._doc_cau_hinh_nhom_gdp(phan_tich)
        )

        self._cot_dau_ra = self._doc_danh_sach_chuoi(
            cot_cfg, "world_bank_dau_ra", "cot.world_bank_dau_ra"
        )
        if "gdp_tier" not in self._cot_dau_ra:
            raise LoiDinhDangDuLieu(
                "Muc 'cot.world_bank_dau_ra' phai chua cot 'gdp_tier'."
            )
        self._cot_truoc_phan_tang = [c for c in self._cot_dau_ra if c != "gdp_tier"]
        self._ten_tep_sach = self._doc_chuoi_khong_rong(
            tep_cfg, "world_bank_sach", "tep_du_lieu.world_bank_sach"
        )
        self._ten_bo_du_lieu = "World Bank"

    def _doc_cau_hinh_nhom_gdp(
        self, phan_tich: dict[str, Any]
    ) -> tuple[str, int, list[str]]:
        """Doc va kiem tra phuong phap, so nhom va danh sach nhan phan tang GDP."""
        nhom_gdp = self._lay_muc_dict(phan_tich, "nhom_gdp")
        phuong_phap = self._doc_chuoi_khong_rong(
            nhom_gdp, "phuong_phap", "phan_tich.nhom_gdp.phuong_phap"
        ).lower()
        if phuong_phap != "quartile":
            raise LoiDinhDangDuLieu(
                f"Phuong phap phan tang '{phuong_phap}' chua duoc ho tro."
            )

        if "so_nhom" not in nhom_gdp:
            raise LoiDinhDangDuLieu(
                "Thieu 'phan_tich.nhom_gdp.so_nhom' trong cau hinh."
            )
        so_nhom = self._kiem_tra_so_nguyen(
            nhom_gdp["so_nhom"], "phan_tich.nhom_gdp.so_nhom"
        )
        if so_nhom < 2:
            raise LoiDinhDangDuLieu(
                "Gia tri 'phan_tich.nhom_gdp.so_nhom' phai lon hon hoac bang 2."
            )

        nhan = self._doc_danh_sach_chuoi(
            nhom_gdp, "nhan", "phan_tich.nhom_gdp.nhan"
        )
        if len(nhan) != so_nhom:
            raise LoiDinhDangDuLieu(
                f"Muc 'phan_tich.nhom_gdp.nhan' phai co dung {so_nhom} nhan."
            )
        return phuong_phap, so_nhom, nhan

    @property
    def nhan_nhom_gdp(self) -> list[str]:
        """Tra ve ban sao danh sach nhan phan tang GDP doc tu cau_hinh.yaml.

        Tham so:
            Khong co tham so.

        Tra ve:
            Danh sach ten nhom GDP tu thap den cao.

        Ngoai le:
            Khong phat ngoai le.
        """
        return list(self._nhan_nhom_gdp)

    def __repr__(self) -> str:
        """Tra ve chuoi mo ta ngan gon BoLamSachWorldBank.

        Tham so:
            Khong co tham so.

        Tra ve:
            Chuoi ghi khoang nam loc va chi so GDP dang cau hinh.

        Ngoai le:
            Khong phat ngoai le.
        """
        return (
            f"BoLamSachWorldBank(chi_so='{self._chi_so}', "
            f"nam_bat_dau={self._nam_dau}, nam_ket_thuc={self._nam_cuoi})"
        )

    def __eq__(self, doi_tuong_khac: object) -> bool:
        """So sanh hai BoLamSachWorldBank theo chi so, khoang nam va phan tang.

        Tham so:
            doi_tuong_khac: Doi tuong can so sanh.

        Tra ve:
            True neu cung lop va cung cau hinh loc/phan tang.

        Ngoai le:
            Khong phat ngoai le.
        """
        if type(self) is not type(doi_tuong_khac):
            return False
        return (
            self._chi_so == doi_tuong_khac._chi_so
            and self._nam_dau == doi_tuong_khac._nam_dau
            and self._nam_cuoi == doi_tuong_khac._nam_cuoi
            and self._so_nhom == doi_tuong_khac._so_nhom
            and self._nhan_nhom_gdp == doi_tuong_khac._nhan_nhom_gdp
            and self._iqr_he_so == doi_tuong_khac._iqr_he_so
        )

    @staticmethod
    def _dem_ngoai_lai_iqr(cot_gdp: pd.Series, he_so_iqr: float) -> int:
        """Dem so gia tri GDP nam ngoai khoang [Q1 - k*IQR, Q3 + k*IQR]."""
        if len(cot_gdp) < 4:
            return 0
        q1 = float(cot_gdp.quantile(0.25))
        q3 = float(cot_gdp.quantile(0.75))
        iqr = q3 - q1
        if iqr <= 0:
            return 0
        nguong_duoi = q1 - he_so_iqr * iqr
        nguong_tren = q3 + he_so_iqr * iqr
        return int(((cot_gdp < nguong_duoi) | (cot_gdp > nguong_tren)).sum())

    @staticmethod
    def _da_chuan_hoa(cot_goc: pd.Series, cot_chuan: pd.Series) -> pd.Series:
        """Danh dau cac dong co chuoi bi thay doi sau khi chuan hoa."""
        return (
            cot_goc.notna()
            & cot_chuan.notna()
            & (cot_goc.astype(str) != cot_chuan)
        )

    def _chuan_hoa_cot_va_kieu(
        self,
        df: pd.DataFrame,
        tk: dict[str, int],
    ) -> pd.DataFrame:
        """Kiem tra cot, cat khoang trang, chuan hoa ISO3 va ep kieu nam/GDP."""
        if df.empty:
            raise LoiDuLieuRong("Bang du lieu World Bank dau vao bi rong.")

        cot_thieu = [c for c in self._cot_bat_buoc if c not in df.columns]
        if cot_thieu:
            raise LoiThieuCot(
                f"Bang World Bank thieu cac cot bat buoc: {', '.join(cot_thieu)}."
            )

        iso_goc = _lam_sach_chuoi(df["countryiso3code"])
        iso_chuan = _chuan_hoa_iso3(df["countryiso3code"])
        ten_chuan = _lam_sach_chuoi(df["country_name"])
        chi_so_chuan = _lam_sach_chuoi(df["indicator_id"])

        tk["danh_muc_chuan_hoa"] = int(
            (
                self._da_chuan_hoa(df["countryiso3code"], iso_chuan)
                | self._da_chuan_hoa(df["country_name"], ten_chuan)
            ).sum()
        )

        nam_goc = _lam_sach_chuoi(df["date"])
        year_so = pd.to_numeric(nam_goc, errors="coerce")
        year_so[year_so.notna() & (year_so % 1 != 0)] = pd.NA

        gdp_goc = _lam_sach_chuoi(df["value"])
        gdp_so = pd.to_numeric(gdp_goc, errors="coerce")

        tk["kieu_sai"] = int(
            (iso_goc.notna() & iso_chuan.isna()).sum()
            + (nam_goc.notna() & year_so.isna()).sum()
            + (gdp_goc.notna() & gdp_so.isna()).sum()
        )

        if year_so.isna().all():
            raise LoiDinhDangDuLieu("Cot 'date' khong co gia tri nam hop le nao.")
        if gdp_so.isna().all():
            raise LoiDinhDangDuLieu(
                "Cot 'value' toan gia tri thieu hoac sai kieu so."
            )

        return pd.DataFrame(
            {
                "country": ten_chuan,
                "iso3": iso_chuan,
                "indicator_id": chi_so_chuan,
                "year": year_so,
                "gdp_per_capita_ppp_2021": gdp_so,
            }
        )

    def _loc_va_khu_trung(
        self,
        bang: pd.DataFrame,
        gioi_han_nam: bool,
        tk: dict[str, int],
    ) -> pd.DataFrame:
        """Loc chi so, bo dong thieu/GDP <= 0, khu trung khoa va loc khoang nam."""
        dung_chi_so = bang["indicator_id"] == self._chi_so
        tk["so_dong_sai_chi_so_loai"] = int((~dung_chi_so).sum())
        bang = bang[dung_chi_so].copy()

        tk["so_dong_iso3_thieu_hoac_sai"] = int(bang["iso3"].isna().sum())
        tk["so_dong_gdp_thieu"] = int(bang["gdp_per_capita_ppp_2021"].isna().sum())

        thieu = bang.isna().any(axis=1)
        tk["gia_tri_thieu"] = int(thieu.sum())
        bang = bang[~thieu].copy()

        bang["year"] = bang["year"].astype(int)
        bang["gdp_per_capita_ppp_2021"] = bang["gdp_per_capita_ppp_2021"].astype(float)

        la_gdp_am_khong = bang["gdp_per_capita_ppp_2021"] <= 0
        tk["so_dong_gdp_am_hoac_khong"] = int(la_gdp_am_khong.sum())
        if tk["so_dong_gdp_am_hoac_khong"] > 0:
            NHAT_KY.warning(
                "Loai %d dong GDP am hoac bang 0.",
                tk["so_dong_gdp_am_hoac_khong"],
            )
        bang = bang[~la_gdp_am_khong].copy()

        trung = bang.duplicated(
            subset=["iso3", "indicator_id", "year"], keep="first"
        )
        tk["ban_ghi_trung"] = int(trung.sum())
        if tk["ban_ghi_trung"] > 0:
            NHAT_KY.warning(
                "Loai %d ban ghi trung khoa (iso3, indicator_id, year).",
                tk["ban_ghi_trung"],
            )
        bang = bang[~trung].copy()

        if gioi_han_nam:
            trong_nam = (bang["year"] >= self._nam_dau) & (
                bang["year"] <= self._nam_cuoi
            )
            tk["so_dong_ngoai_khoang_nam"] = int((~trong_nam).sum())
            bang = bang[trong_nam].copy()
        else:
            tk["so_dong_ngoai_khoang_nam"] = 0
        return bang

    def chuan_hoa_du_lieu(
        self,
        df: pd.DataFrame,
        gioi_han_nam: bool = True,
    ) -> pd.DataFrame:
        """Chuan hoa cot, ISO3, kieu du lieu, khu trung va loc theo cau_hinh.yaml.

        Tham so:
            df: Bang du lieu World Bank tho doc tu bo nap API/bo dem.
            gioi_han_nam: Neu True se gioi han nam trong [nam_bat_dau, nam_ket_thuc].

        Tra ve:
            Bang du lieu sach gom cac cot truoc phan tang theo cau_hinh.yaml.

        Ngoai le:
            LoiDuLieuRong: Khi bang dau vao rong hoac khong con ban ghi sau loc.
            LoiThieuCot: Khi thieu mot hoac nhieu cot bat buoc.
            LoiDinhDangDuLieu: Khi cot date hoac value toan gia tri thieu/sai kieu.
        """
        tk: dict[str, int] = {"so_dong_vao": int(len(df))}
        bang = self._chuan_hoa_cot_va_kieu(df=df, tk=tk)
        bang = self._loc_va_khu_trung(bang=bang, gioi_han_nam=gioi_han_nam, tk=tk)

        if bang.empty:
            raise LoiDuLieuRong(
                "Khong con ban ghi World Bank hop le nao sau khi lam sach."
            )

        tk["so_dong_gdp_ngoai_lai_iqr"] = self._dem_ngoai_lai_iqr(
            bang["gdp_per_capita_ppp_2021"], he_so_iqr=self._iqr_he_so
        )
        tk["so_dong_ra"] = int(len(bang))
        self._thong_ke_chi_tiet = tk

        NHAT_KY.info(
            "Chuan hoa World Bank xong: vao=%d, ra=%d, thieu=%d, trung=%d, "
            "gdp_am_khong=%d, ngoai_lai_iqr=%d.",
            tk["so_dong_vao"],
            tk["so_dong_ra"],
            tk["gia_tri_thieu"],
            tk["ban_ghi_trung"],
            tk["so_dong_gdp_am_hoac_khong"],
            tk["so_dong_gdp_ngoai_lai_iqr"],
        )

        cot_thieu = [c for c in self._cot_truoc_phan_tang if c not in bang.columns]
        if cot_thieu:
            raise LoiThieuCot(
                f"Bang thieu cac cot theo cau hinh: {', '.join(cot_thieu)}."
            )
        return (
            bang[self._cot_truoc_phan_tang]
            .sort_values(["year", "iso3"])
            .reset_index(drop=True)
        )

    def _gan_nhom_mot_nam(self, cot_gdp: pd.Series, nam: int) -> pd.Series:
        """Phan tang cho mot nam theo so_nhom va nhan doc tu cau_hinh.yaml."""
        so_dong = len(cot_gdp)
        if so_dong < self._so_nhom:
            NHAT_KY.warning(
                "Nam %d chi co %d quoc gia (< %d), dung phan vi xep hang de gan nhom.",
                nam,
                so_dong,
                self._so_nhom,
            )
            phan_vi = cot_gdp.rank(method="first", pct=True)
            cac_moc = [i / self._so_nhom for i in range(self._so_nhom + 1)]
            nhom = pd.cut(
                phan_vi,
                bins=cac_moc,
                labels=self._nhan_nhom_gdp,
                include_lowest=True,
            )
            return nhom.astype(str)

        try:
            nhom = pd.qcut(cot_gdp, q=self._so_nhom, labels=self._nhan_nhom_gdp)
        except ValueError:
            xep_hang = cot_gdp.rank(method="first")
            nhom = pd.qcut(xep_hang, q=self._so_nhom, labels=self._nhan_nhom_gdp)
        return nhom.astype(str)

    def phan_tang_gdp_theo_nam(self, df_chuan: pd.DataFrame) -> pd.DataFrame:
        """Phan nhom quoc gia theo GDP PPP rieng tung nam dua tren cau_hinh.yaml.

        Tham so:
            df_chuan: Bang World Bank da chuan hoa truoc phan tang.

        Tra ve:
            Bang moi gom du cac cot theo 'cot.world_bank_dau_ra' trong cau_hinh.yaml.

        Ngoai le:
            LoiDuLieuRong: Khi bang dau vao bi rong.
            LoiThieuCot: Khi bang thieu cot can thiet de phan tang.
        """
        if df_chuan.empty:
            raise LoiDuLieuRong("Bang du lieu World Bank rong, khong the phan tang.")

        cot_thieu = [
            c for c in self._cot_truoc_phan_tang if c not in df_chuan.columns
        ]
        if cot_thieu:
            raise LoiThieuCot(
                f"Bang thieu cot de phan tang GDP: {', '.join(cot_thieu)}."
            )

        # Sap xep co dinh theo (year, gdp, iso3) de ket qua rank/qcut luon tai lap
        bang = (
            df_chuan[self._cot_truoc_phan_tang]
            .copy()
            .sort_values(["year", "gdp_per_capita_ppp_2021", "iso3"])
            .reset_index(drop=True)
        )

        cac_nhom_nam: list[pd.Series] = []
        for nam, nhom_df in bang.groupby("year", sort=True):
            cac_nhom_nam.append(
                self._gan_nhom_mot_nam(
                    cot_gdp=nhom_df["gdp_per_capita_ppp_2021"],
                    nam=int(nam),
                )
            )

        bang["gdp_tier"] = pd.concat(cac_nhom_nam).reindex(bang.index)
        ket_qua = (
            bang[self._cot_dau_ra]
            .sort_values(["year", "iso3"])
            .reset_index(drop=True)
        )
        return ket_qua

    def lam_sach(
        self,
        df: pd.DataFrame,
        gioi_han_nam: bool = True,
    ) -> pd.DataFrame:
        """Lam sach va phan tang GDP World Bank (khong sua df, khong ghi tep).

        Tham so:
            df: Bang du lieu World Bank tho doc tu API hoac bo dem.
            gioi_han_nam: Neu True se gioi han nam trong [nam_bat_dau, nam_ket_thuc].

        Tra ve:
            Bang sach voi cac cot theo 'cot.world_bank_dau_ra' trong cau_hinh.yaml.

        Ngoai le:
            LoiDuLieuRong: Khi bang dau vao rong hoac het du lieu sau loc.
            LoiThieuCot: Khi thieu cot bat buoc.
            LoiDinhDangDuLieu: Khi cot date hoac value toan gia tri thieu/sai kieu.
        """
        df_chuan = self.chuan_hoa_du_lieu(df=df, gioi_han_nam=gioi_han_nam)
        ket_qua = self.phan_tang_gdp_theo_nam(df_chuan=df_chuan)
        self._thong_ke_chi_tiet["so_nam_phan_tang"] = int(ket_qua["year"].nunique())

        NHAT_KY.info(
            "Lam sach va phan tang World Bank xong: %d dong, %d nam (%d-%d).",
            len(ket_qua),
            self._thong_ke_chi_tiet["so_nam_phan_tang"],
            int(ket_qua["year"].min()),
            int(ket_qua["year"].max()),
        )
        return ket_qua


def _chon_bo_lam_sach(
    df: pd.DataFrame,
    cau_hinh: QuanLyCauHinh | dict[str, Any] | None = None,
) -> BoLamSachCoSo:
    """Tu dong chon bo lam sach phu hop dua tren luoc do cot cua DataFrame."""
    if df.empty:
        raise LoiDuLieuRong("Bang du lieu dau vao bi rong.")

    tap_cot = set(df.columns)
    if "Date" in tap_cot:
        lop: type[BoLamSachCoSo] = BoLamSachEmberThang
    elif "Year" in tap_cot:
        lop = BoLamSachEmberNam
    elif {"countryiso3code", "indicator_id", "date", "value"} & tap_cot:
        lop = BoLamSachWorldBank
    else:
        raise LoiThieuCot(
            "Khong nhan dien duoc luoc do du lieu (thieu cot 'Date', 'Year' "
            "hoac cac cot World Bank bat buoc)."
        )

    return lop.tu_tep_cau_hinh() if cau_hinh is None else lop(cau_hinh)


def lam_sach(df: pd.DataFrame) -> pd.DataFrame:
    """Ham cong khai lam sach bang du lieu tho (Ember Yearly, Monthly hoac World Bank).

    Tham so:
        df: Bang du lieu tho doc tu nguon (khong bi sua doi trong qua trinh chay).

    Tra ve:
        Bang du lieu moi da duoc lam sach va chuan hoa theo cau_hinh.yaml.

    Ngoai le:
        LoiDuLieuRong: Khi bang rong hoac khong con ban ghi sau lam sach.
        LoiThieuCot: Khi thieu cot bat buoc.
        LoiDinhDangDuLieu: Khi du lieu hoac cau hinh sai dinh dang.
    """
    bo_lam_sach = _chon_bo_lam_sach(df)
    return bo_lam_sach.lam_sach(df)


def thong_ke_lam_sach(
    truoc: pd.DataFrame,
    sau: pd.DataFrame,
) -> dict[str, int]:
    """Ham cong khai thong ke 4 nhom khuyet tat da xu ly giua bang truoc va bang sau.

    Tham so:
        truoc: Bang du lieu tho truoc khi lam sach.
        sau: Bang du lieu sach sau khi lam sach.

    Tra ve:
        Tu dien gom dung 4 khoa: gia_tri_thieu, ban_ghi_trung, kieu_sai,
        danh_muc_chuan_hoa (gia tri nguyen).

    Ngoai le:
        LoiDuLieuRong: Khi bang truoc hoac bang sau rong.
        LoiThieuCot: Khi thieu cot bat buoc.
        LoiDinhDangDuLieu: Khi du lieu hoac cau hinh sai dinh dang.
    """
    if sau.empty:
        raise LoiDuLieuRong("Bang du lieu sau khi lam sach khong duoc rong.")
    bo_lam_sach = _chon_bo_lam_sach(truoc)
    bo_lam_sach.lam_sach(truoc)
    return bo_lam_sach.thong_ke()


def lam_sach_ember_nam(
    df: pd.DataFrame,
    cau_hinh: QuanLyCauHinh | dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Ham vo mong lam sach du lieu Ember Yearly theo cau hinh YAML.

    Tham so:
        df: Bang du lieu Ember Yearly tho.
        cau_hinh: Doi tuong QuanLyCauHinh hoac dict; neu None se doc cau_hinh.yaml.

    Tra ve:
        Bang du lieu Ember Yearly da lam sach va chuan hoa.

    Ngoai le:
        LoiDuLieuRong: Khi bang rong hoac khong con du lieu sau loc.
        LoiThieuCot: Khi thieu cot bat buoc.
        LoiDinhDangDuLieu: Khi du lieu hoac cau hinh sai dinh dang.
    """
    bo_lam_sach = (
        BoLamSachEmberNam.tu_tep_cau_hinh()
        if cau_hinh is None
        else BoLamSachEmberNam(cau_hinh)
    )
    return bo_lam_sach.lam_sach(df)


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


def lam_sach_world_bank(
    df: pd.DataFrame,
    cau_hinh: QuanLyCauHinh | dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Ham vo mong lam sach va phan tang du lieu GDP World Bank theo cau hinh YAML.

    Tham so:
        df: Bang du lieu World Bank tho.
        cau_hinh: Doi tuong QuanLyCauHinh hoac dict; neu None se doc cau_hinh.yaml.

    Tra ve:
        Bang du lieu World Bank sach gom cac cot theo 'cot.world_bank_dau_ra'.

    Ngoai le:
        LoiDuLieuRong: Khi bang rong hoac khong con du lieu sau loc.
        LoiThieuCot: Khi thieu cot bat buoc.
        LoiDinhDangDuLieu: Khi du lieu hoac cau hinh sai dinh dang.
    """
    bo_lam_sach = (
        BoLamSachWorldBank.tu_tep_cau_hinh()
        if cau_hinh is None
        else BoLamSachWorldBank(cau_hinh)
    )
    return bo_lam_sach.lam_sach(df)