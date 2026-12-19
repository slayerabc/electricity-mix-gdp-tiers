"""Lop truu tuong, lop boc bang du lieu va cac ngoai le dung chung."""

from __future__ import annotations

from abc import ABC, abstractmethod
import logging
from pathlib import Path
from typing import Any, Self

import pandas as pd

from .cau_hinh import QuanLyCauHinh

NHAT_KY = logging.getLogger(__name__)
DUONG_DAN_CAU_HINH_MAC_DINH = Path(__file__).resolve().parents[2] / "cau_hinh.yaml"


class LoiDuLieu(Exception):
    """Ngoai le goc cho moi loi lien quan den du lieu trong du an.

    Tham so:
        thong_bao: Mo ta chi tiet loi da xay ra.

    Tra ve:
        Khong tra ve gia tri.

    Ngoai le:
        Khong phat ngoai le phu.
    """


class LoiTepKhongTonTai(LoiDuLieu):
    """Ngoai le khi duong dan tep du lieu khong ton tai hoac khong phai tep.

    Tham so:
        thong_bao: Mo ta ten tep bi thieu.

    Tra ve:
        Khong tra ve gia tri.

    Ngoai le:
        Khong phat ngoai le phu.
    """


class LoiDinhDangDuLieu(LoiDuLieu):
    """Ngoai le khi tep du lieu sai duoi, sai encoding hoac sai dinh dang.

    Tham so:
        thong_bao: Mo ta chi tiet loi dinh dang.

    Tra ve:
        Khong tra ve gia tri.

    Ngoai le:
        Khong phat ngoai le phu.
    """


class LoiThieuCot(LoiDuLieu):
    """Ngoai le khi bang du lieu thieu mot hoac nhieu cot bat buoc.

    Tham so:
        thong_bao: Mo ta tep va danh sach cot bi thieu.

    Tra ve:
        Khong tra ve gia tri.

    Ngoai le:
        Khong phat ngoai le phu.
    """


class LoiDuLieuRong(LoiDuLieu):
    """Ngoai le khi tep hoac bang du lieu khong co ban ghi nao.

    Tham so:
        thong_bao: Mo ta nguon du lieu bi rong.

    Tra ve:
        Khong tra ve gia tri.

    Ngoai le:
        Khong phat ngoai le phu.
    """


class LoiKetNoiApi(LoiDuLieu):
    """Ngoai le khi goi REST API that bai hoac nhan phan hoi loi.

    Tham so:
        thong_bao: Mo ta loi ket noi hoac ma trang thai HTTP.

    Tra ve:
        Khong tra ve gia tri.

    Ngoai le:
        Khong phat ngoai le phu.
    """



DuLieuError = LoiDuLieu
ThieuCotError = LoiThieuCot
DuLieuRongError = LoiDuLieuRong


class BoNapDuLieu(ABC):
    """Lop truu tuong dinh nghia giao dien chung cho cac bo nap du lieu.

    Tham so:
        duong_dan: Duong dan toi tep hoac bo dem du lieu nguon.

    Tra ve:
        Doi tuong bo nap du lieu.

    Ngoai le:
        Khong phat ngoai le khi khoi tao.
    """

    def __init__(self, duong_dan: str | Path) -> None:
        """Khoi tao bo nap voi duong dan du lieu.

        Tham so:
            duong_dan: Duong dan toi tep du lieu nguon.

        Tra ve:
            Khong tra ve gia tri.

        Ngoai le:
            Khong phat ngoai le khi khoi tao.
        """
        self._duong_dan = Path(duong_dan)

    @property
    def duong_dan(self) -> Path:
        """Tra ve duong dan tep du lieu dang duoc cau hinh.

        Tham so:
            Khong co tham so.

        Tra ve:
            Doi tuong Path tro toi tep du lieu.

        Ngoai le:
            Khong phat ngoai le.
        """
        return self._duong_dan

    @abstractmethod
    def nap(self) -> pd.DataFrame:
        """Doc du lieu tu nguon va tra ve bang pandas DataFrame.

        Tham so:
            Khong co tham so.

        Tra ve:
            Bang du lieu tho dang pandas DataFrame.

        Ngoai le:
            LoiDuLieu: Khi qua trinh nap hoac kiem tra du lieu that bai.
        """

    def __repr__(self) -> str:
        """Tra ve chuoi bieu dien ngan gon cua bo nap de ghi nhat ky.

        Tham so:
            Khong co tham so.

        Tra ve:
            Chuoi mo ta ten lop va duong dan tep.

        Ngoai le:
            Khong phat ngoai le.
        """
        return f"{self.__class__.__name__}(duong_dan='{self._duong_dan}')"

    def __eq__(self, doi_tuong_khac: object) -> bool:
        """So sanh hai bo nap theo loai lop va duong dan tep.

        Tham so:
            doi_tuong_khac: Doi tuong can so sanh.

        Tra ve:
            True neu cung lop va cung duong dan, nguoc lai False.

        Ngoai le:
            Khong phat ngoai le.
        """
        if type(self) is not type(doi_tuong_khac):
            return False
        return self._duong_dan == doi_tuong_khac.duong_dan


class BoLamSachCoSo(ABC):
    """Lop truu tuong dung chung cho cac bo lam sach du lieu theo cau_hinh.yaml.

    Tham so:
        cau_hinh: Doi tuong QuanLyCauHinh hoac tu dien doc tu cau_hinh.yaml.

    Tra ve:
        Doi tuong lop con ke thua BoLamSachCoSo.

    Ngoai le:
        LoiDinhDangDuLieu: Khi cau hinh sai kieu hoac thieu tham so dung chung.
    """

    def __init__(self, cau_hinh: QuanLyCauHinh | dict[str, Any]) -> None:
        """Luu cau hinh duoc tiem vao, doc duong dan interim va bang ma ky tu.

        Tham so:
            cau_hinh: Doi tuong QuanLyCauHinh hoac dict cau hinh YAML.

        Tra ve:
            Khong tra ve gia tri.

        Ngoai le:
            LoiDinhDangDuLieu: Khi cau hinh sai kieu hoac thieu duong_dan/tham_so.
        """
        if isinstance(cau_hinh, QuanLyCauHinh):
            self._quan_ly_cau_hinh: QuanLyCauHinh | None = cau_hinh
            self._du_lieu_cau_hinh: dict[str, Any] = cau_hinh.du_lieu
        elif isinstance(cau_hinh, dict):
            self._quan_ly_cau_hinh = None
            self._du_lieu_cau_hinh = cau_hinh
        else:
            raise LoiDinhDangDuLieu("cau_hinh phai la QuanLyCauHinh hoac dict.")

        duong_dan_cfg = self._lay_muc_dict(self._du_lieu_cau_hinh, "duong_dan")
        interim = self._doc_chuoi_khong_rong(
            duong_dan_cfg, "interim", "duong_dan.interim"
        )
        self._thu_muc_interim = Path(interim)

        tham_so_cfg = self._lay_muc_dict(self._du_lieu_cau_hinh, "tham_so")
        self._encoding = self._doc_chuoi_khong_rong(
            tham_so_cfg, "encoding", "tham_so.encoding"
        )

        self._cot_dau_ra: list[str] = []
        self._ten_tep_sach: str = ""
        self._ten_bo_du_lieu: str = self.__class__.__name__
        self._thong_ke_chi_tiet: dict[str, int] = {}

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

    @staticmethod
    def _kiem_tra_so_thuc_khong_am(gia_tri: object, ten_tham_so: str) -> float:
        """Kiem tra gia tri cau hinh la so thuc khong am (khong phai bool)."""
        if isinstance(gia_tri, bool) or not isinstance(gia_tri, (int, float)):
            raise LoiDinhDangDuLieu(
                f"Gia tri '{ten_tham_so}' phai la so thuc khong am."
            )
        ket_qua = float(gia_tri)
        if ket_qua < 0:
            raise LoiDinhDangDuLieu(
                f"Gia tri '{ten_tham_so}' phai lon hon hoac bang 0."
            )
        return ket_qua

    @staticmethod
    def _doc_chuoi_khong_rong(
        muc: dict[str, Any],
        khoa: str,
        duong_dan_khoa: str,
    ) -> str:
        """Doc mot gia tri chuoi bat buoc khong rong tu tu dien cau hinh."""
        gia_tri = muc.get(khoa)
        if not isinstance(gia_tri, str) or not gia_tri.strip():
            raise LoiDinhDangDuLieu(
                f"Thieu hoac sai chuoi '{duong_dan_khoa}' trong cau hinh."
            )
        return gia_tri.strip()

    @staticmethod
    def _doc_danh_sach_chuoi(
        muc: dict[str, Any],
        khoa: str,
        duong_dan_khoa: str,
    ) -> list[str]:
        """Doc danh sach chuoi khong rong tu tu dien cau hinh."""
        danh_sach = muc.get(khoa)
        if not isinstance(danh_sach, list) or not danh_sach:
            raise LoiDinhDangDuLieu(
                f"Thieu danh sach '{duong_dan_khoa}' trong cau hinh."
            )
        ket_qua = [str(muc_con).strip() for muc_con in danh_sach]
        if any(not muc_con for muc_con in ket_qua):
            raise LoiDinhDangDuLieu(
                f"Danh sach '{duong_dan_khoa}' chua phan tu rong."
            )
        return ket_qua

    @classmethod
    def _doc_khoang_nam(
        cls,
        phan_tich: dict[str, Any],
        khoa_bat_dau: str,
    ) -> tuple[int, int]:
        """Doc va kiem tra khoang nam [bat_dau, ket_thuc] tu muc phan_tich."""
        if khoa_bat_dau not in phan_tich:
            raise LoiDinhDangDuLieu(
                f"Thieu 'phan_tich.{khoa_bat_dau}' trong cau hinh."
            )
        if "nam_ket_thuc" not in phan_tich:
            raise LoiDinhDangDuLieu("Thieu 'phan_tich.nam_ket_thuc' trong cau hinh.")
        nam_dau = cls._kiem_tra_so_nguyen(
            phan_tich[khoa_bat_dau], f"phan_tich.{khoa_bat_dau}"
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

    @classmethod
    def tu_tep_cau_hinh(
        cls,
        duong_dan: str | Path = DUONG_DAN_CAU_HINH_MAC_DINH,
    ) -> Self:
        """Tao doi tuong bo lam sach tu duong dan tep cau_hinh.yaml.

        Tham so:
            duong_dan: Duong dan toi tep cau_hinh.yaml.

        Tra ve:
            Doi tuong thuoc lop con da gan QuanLyCauHinh.

        Ngoai le:
            CauHinhError: Khi tep cau hinh khong ton tai hoac sai cau truc.
            LoiDinhDangDuLieu: Khi tham so cau hinh thieu hoac sai kieu.
        """
        return cls(QuanLyCauHinh(duong_dan))

    @property
    def encoding(self) -> str:
        """Tra ve bang ma ky tu doc tu tham_so.encoding cua cau_hinh.yaml.

        Tham so:
            Khong co tham so.

        Tra ve:
            Ten bang ma ky tu, vi du "utf-8".

        Ngoai le:
            Khong phat ngoai le.
        """
        return self._encoding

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

    def luu_du_lieu(
        self,
        df_sach: pd.DataFrame,
        duong_dan_ra: str | Path | None = None,
    ) -> Path:
        """Luu bang du lieu sach ra tep CSV trong thu muc interim theo cau_hinh.yaml.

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
            raise LoiDuLieuRong(
                f"Khong the luu bang {self._ten_bo_du_lieu} sach bi rong."
            )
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
        df_sach.to_csv(dich, index=False, encoding=self._encoding)
        NHAT_KY.info(
            "Da luu du lieu %s sach tai '%s' (%d dong).",
            self._ten_bo_du_lieu,
            dich,
            len(df_sach),
        )
        return dich

    @abstractmethod
    def lam_sach(
        self,
        df: pd.DataFrame,
        gioi_han_nam: bool = True,
    ) -> pd.DataFrame:
        """Lam sach bang du lieu va tra ve DataFrame moi (khong sua df, khong ghi tep).

        Tham so:
            df: Bang du lieu tho dau vao.
            gioi_han_nam: Neu True se loc theo khoang nam trong cau_hinh.yaml.

        Tra ve:
            Bang du lieu da lam sach va chuan hoa.

        Ngoai le:
            LoiDuLieuRong: Khi bang rong hoac khong con du lieu sau loc.
            LoiThieuCot: Khi thieu cot bat buoc.
            LoiDinhDangDuLieu: Khi cot so/thoi gian sai dinh dang.
        """


class BangDuLieu:
    """Dong goi bang du lieu pandas va cung cap cac thong tin co ban.

    Tham so:
        du_lieu: Bang pandas DataFrame can dong goi.

    Tra ve:
        Doi tuong BangDuLieu.

    Ngoai le:
        Khong phat ngoai le khi khoi tao.
    """

    def __init__(self, du_lieu: pd.DataFrame) -> None:
        """Khoi tao BangDuLieu bang ban sao cua DataFrame truyen vao.

        Tham so:
            du_lieu: Bang pandas DataFrame dau vao.

        Tra ve:
            Khong tra ve gia tri.

        Ngoai le:
            Khong phat ngoai le.
        """
        self.du_lieu = du_lieu.copy()

    def __len__(self) -> int:
        """Tra ve so dong cua bang du lieu.

        Tham so:
            Khong co tham so.

        Tra ve:
            So nguyen la so dong trong bang.

        Ngoai le:
            Khong phat ngoai le.
        """
        return len(self.du_lieu)

    def __repr__(self) -> str:
        """Tra ve chuoi mo ta kich thuoc bang du lieu.

        Tham so:
            Khong co tham so.

        Tra ve:
            Chuoi mo ta so dong va so cot.

        Ngoai le:
            Khong phat ngoai le.
        """
        return f"BangDuLieu(so_dong={len(self)}, so_cot={self.so_cot})"

    @property
    def so_cot(self) -> int:
        """Tra ve so cot cua bang du lieu.

        Tham so:
            Khong co tham so.

        Tra ve:
            So nguyen la so cot trong bang.

        Ngoai le:
            Khong phat ngoai le.
        """
        return len(self.du_lieu.columns)