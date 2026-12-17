"""Doc, kiem tra tinh hop le va cung cap tham so tu tep cau hinh.yaml."""

from pathlib import Path
from typing import Any

import yaml


class CauHinhError(Exception):
    """Loi khi tep cau hinh khong ton tai, sai cu phap hoac sai gia tri.

    Tham so:
        thong_bao: Mo ta chi tiet loi cau hinh.

    Tra ve:
        Khong tra ve gia tri.

    Ngoai le:
        Khong phat ngoai le phu.
    """


class QuanLyCauHinh:
    """Doc, kiem tra va cung cap tham so cau hinh cua du an.

    Tham so:
        duong_dan: Duong dan toi tep cau_hinh.yaml.

    Tra ve:
        Doi tuong QuanLyCauHinh.

    Ngoai le:
        CauHinhError: Khi tep khong ton tai, loi cu phap YAML hoac thieu khoa.
    """

    def __init__(self, duong_dan: str | Path) -> None:
        """Khoi tao bo quan ly cau hinh va kiem tra tinh hop le cua tep.

        Tham so:
            duong_dan: duong dan toi tep cau hinh YAML.

        Tra ve:
            None.

        Ngoai le:
            CauHinhError: khi tep khong ton tai, loi cu phap YAML hoac thieu/sai gia tri.
        """
        self._duong_dan = Path(duong_dan)
        if not self._duong_dan.is_file():
            raise CauHinhError(f"Khong tim thay tep cau hinh: {self._duong_dan}")
        try:
            noi_dung = self._duong_dan.read_text(encoding="utf-8")
            du_lieu = yaml.safe_load(noi_dung)
        except (OSError, yaml.YAMLError) as exc:
            raise CauHinhError(f"Khong doc duoc tep cau hinh: {exc}") from exc
        if not isinstance(du_lieu, dict):
            raise CauHinhError("Noi dung cau hinh phai la mot tu dien (dict)")
        self._du_lieu: dict[str, Any] = du_lieu
        self._kiem_tra()

    def _kiem_tra(self) -> None:
        """Kiem tra cac muc bat buoc va mien gia tri trong cau hinh."""
        for muc in ("duong_dan", "tep_du_lieu", "phan_tich", "cot"):
            if muc not in self._du_lieu:
                raise CauHinhError(f"Thieu muc '{muc}' trong cau hinh")
            if not isinstance(self._du_lieu[muc], dict):
                raise CauHinhError(f"Muc '{muc}' phai la mot tu dien (dict)")

        phan_tich = self._du_lieu["phan_tich"]
        for khoa_nam in ("nam_bat_dau", "nam_ket_thuc"):
            if khoa_nam not in phan_tich:
                raise CauHinhError(f"Thieu '{khoa_nam}' trong muc 'phan_tich'")
            gia_tri = phan_tich[khoa_nam]
            if isinstance(gia_tri, bool) or not isinstance(gia_tri, int):
                raise CauHinhError(f"Gia tri '{khoa_nam}' phai la so nguyen")

        if self.nam_bat_dau > self.nam_ket_thuc:
            raise CauHinhError("Nam bat dau phai nho hon hoac bang nam ket thuc")

    @property
    def du_lieu(self) -> dict[str, Any]:
        """Tra ve toan bo noi dung cau hinh da kiem tra.

        Tham so:
            Khong co.

        Tra ve:
            Tu dien chua cac tham so cau hinh cua du an.

        Ngoai le:
            Khong phat sinh.
        """
        return self._du_lieu

    @property
    def nam_bat_dau(self) -> int:
        """Tra ve nam bat dau cua khoang phan tich.

        Tham so:
            Khong co.

        Tra ve:
            So nguyen chi nam bat dau phan tich.

        Ngoai le:
            CauHinhError: khi thieu hoac sai kieu gia tri 'nam_bat_dau'.
        """
        try:
            gia_tri = self._du_lieu["phan_tich"]["nam_bat_dau"]
            if isinstance(gia_tri, bool) or not isinstance(gia_tri, int):
                raise CauHinhError("Gia tri 'nam_bat_dau' phai la so nguyen")
            return gia_tri
        except KeyError as exc:
            raise CauHinhError("Thieu 'nam_bat_dau' trong muc 'phan_tich'") from exc

    @property
    def nam_ket_thuc(self) -> int:
        """Tra ve nam ket thuc cua khoang phan tich.

        Tham so:
            Khong co.

        Tra ve:
            So nguyen chi nam ket thuc phan tich.

        Ngoai le:
            CauHinhError: khi thieu hoac sai kieu gia tri 'nam_ket_thuc'.
        """
        try:
            gia_tri = self._du_lieu["phan_tich"]["nam_ket_thuc"]
            if isinstance(gia_tri, bool) or not isinstance(gia_tri, int):
                raise CauHinhError("Gia tri 'nam_ket_thuc' phai la so nguyen")
            return gia_tri
        except KeyError as exc:
            raise CauHinhError("Thieu 'nam_ket_thuc' trong muc 'phan_tich'") from exc

    def duong_dan(self, khoa: str) -> Path:
        """Tra ve duong dan tuong doi theo khoa trong muc duong_dan.

        Tham so:
            khoa: ten khoa duong dan can lay.

        Tra ve:
            Doi tuong Path tuong ung voi khoa cau hinh.

        Ngoai le:
            CauHinhError: khi khong ton tai khoa duong dan yeu cau.
        """
        try:
            return Path(self._du_lieu["duong_dan"][khoa])
        except KeyError as exc:
            raise CauHinhError(f"Khong co duong dan '{khoa}'") from exc