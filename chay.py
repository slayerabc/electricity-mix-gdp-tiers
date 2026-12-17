"""Diem vao duy nhat cua chuong trinh phan tich co cau nguon dien va nhom GDP."""

from __future__ import annotations

import argparse
import copy
import json
import logging
from pathlib import Path
import platform
import random
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

from src.co_cau_dien_gdp.bieu_do import (
    ve_bieu_do_gdp,
    ve_bieu_do_mua,
    ve_bieu_do_nam,
)
from src.co_cau_dien_gdp.cau_hinh import CauHinhError, QuanLyCauHinh
from src.co_cau_dien_gdp.lam_sach import (
    BoLamSachEmberNam,
    BoLamSachEmberThang,
    BoLamSachWorldBank,
)
from src.co_cau_dien_gdp.lop_co_so import LoiDuLieu, LoiTepKhongTonTai
from src.co_cau_dien_gdp.nap import BoNapEmberCsv, BoNapWorldBankApi
from src.co_cau_dien_gdp.phan_tich import (
    PhanTichNhomGdp,
    PhanTichTheoMua,
    PhanTichXuHuongNam,
    TongHopDienGdp,
)

NHAT_KY = logging.getLogger(__name__)

CAC_GIAI_DOAN: tuple[str, ...] = (
    "nap",
    "lam-sach",
    "phan-tich",
    "bieu-do",
    "tat-ca",
)
KHOA_DUONG_DAN_BAT_BUOC: tuple[str, ...] = (
    "interim",
    "processed",
    "bang",
    "hinh",
    "tom_tat",
    "nhat_ky",
)
KHOA_TEP_BAT_BUOC: tuple[str, ...] = (
    "san_luong_dien_theo_nam",
    "san_luong_dien_theo_thang",
    "ember_nam_sach",
    "ember_thang_sach",
    "world_bank_sach",
    "thong_ke_lam_sach",
    "du_lieu_tong_hop",
    "bang_trung_vi_gdp",
    "bang_chenh_lech_gdp",
    "bang_co_cau_gdp",
    "bang_co_cau_nam",
    "bang_bien_dong_nam",
    "bang_so_sanh_quoc_gia",
    "bang_quoc_gia_tieu_bieu",
    "bang_co_cau_mua",
    "bang_xu_huong_mua_nam",
)


def _lay_muc_dict(cau_hinh: dict[str, Any], khoa: str) -> dict[str, Any]:
    """Lay mot muc bat buoc dang tu dien tu cau_hinh.yaml.

    Tham so:
        cau_hinh: Tu dien cau hinh da doc tu cau_hinh.yaml.
        khoa: Ten khoa cap mot can lay.

    Tra ve:
        Tu dien con tuong ung voi khoa.

    Ngoai le:
        CauHinhError: Khi thieu muc hoac gia tri khong phai dict.
    """
    muc = cau_hinh.get(khoa)
    if not isinstance(muc, dict):
        raise CauHinhError(f"Thieu muc '{khoa}' hop le trong cau_hinh.yaml.")
    return muc


def _kiem_tra_chuoi(gia_tri: Any, ten_khoa: str) -> str:
    """Kiem tra gia tri la chuoi khong rong va tra ve chuoi da cat khoang trang.

    Tham so:
        gia_tri: Gia tri can kiem tra.
        ten_khoa: Duong dan khoa trong YAML de ghi ro khi bao loi.

    Tra ve:
        Chuoi hop le da strip().

    Ngoai le:
        CauHinhError: Khi gia tri khong phai chuoi hoac rong.
    """
    if not isinstance(gia_tri, str) or not gia_tri.strip():
        raise CauHinhError(f"Thieu hoac sai chuoi '{ten_khoa}' trong cau_hinh.yaml.")
    return gia_tri.strip()


def _kiem_tra_so_nguyen(
    gia_tri: Any,
    ten_khoa: str,
    toi_thieu: int | None = None,
) -> int:
    """Kiem tra gia tri cau hinh la so nguyen (khong phai bool).

    Tham so:
        gia_tri: Gia tri can kiem tra.
        ten_khoa: Duong dan khoa trong YAML de ghi ro khi bao loi.
        toi_thieu: Nguong nho nhat cho phep (neu co).

    Tra ve:
        So nguyen hop le.

    Ngoai le:
        CauHinhError: Khi gia tri sai kieu hoac nho hon nguong toi thieu.
    """
    if isinstance(gia_tri, bool) or not isinstance(gia_tri, int):
        raise CauHinhError(f"Gia tri '{ten_khoa}' phai la so nguyen.")
    if toi_thieu is not None and gia_tri < toi_thieu:
        raise CauHinhError(f"Gia tri '{ten_khoa}' phai >= {toi_thieu}.")
    return gia_tri


def _lay_duong_dan(ql_cau_hinh: QuanLyCauHinh, khoa: str) -> Path:
    """Lay duong dan tuong doi tu QuanLyCauHinh va kiem tra khong rong.

    Tham so:
        ql_cau_hinh: Doi tuong QuanLyCauHinh da khoi tao.
        khoa: Ten khoa trong muc duong_dan.

    Tra ve:
        Doi tuong Path tuong doi tinh tu thu muc goc kho.

    Ngoai le:
        CauHinhError: Khi thieu khoa hoac duong dan khong hop le.
    """
    muc = _lay_muc_dict(ql_cau_hinh.du_lieu, "duong_dan")
    _kiem_tra_chuoi(muc.get(khoa), f"duong_dan.{khoa}")
    return ql_cau_hinh.duong_dan(khoa)


def _lay_ten_tep(cau_hinh: dict[str, Any], khoa: str) -> str:
    """Lay ten tep tin bat buoc tu muc tep_du_lieu cua cau_hinh.yaml.

    Tham so:
        cau_hinh: Tu dien cau hinh da doc tu cau_hinh.yaml.
        khoa: Ten khoa trong muc tep_du_lieu.

    Tra ve:
        Chuoi ten tep tin hop le.

    Ngoai le:
        CauHinhError: Khi thieu khoa hoac ten tep khong hop le.
    """
    muc = _lay_muc_dict(cau_hinh, "tep_du_lieu")
    return _kiem_tra_chuoi(muc.get(khoa), f"tep_du_lieu.{khoa}")


def _lay_encoding(cau_hinh: dict[str, Any]) -> str:
    """Lay bang ma ky tu bat buoc tu tham_so.encoding trong cau_hinh.yaml.

    Tham so:
        cau_hinh: Tu dien cau hinh cua du an.

    Tra ve:
        Ten bang ma ky tu.

    Ngoai le:
        CauHinhError: Khi thieu hoac sai kieu tham_so.encoding.
    """
    tham_so = _lay_muc_dict(cau_hinh, "tham_so")
    return _kiem_tra_chuoi(tham_so.get("encoding"), "tham_so.encoding")


def _lay_seed(cau_hinh: dict[str, Any]) -> int:
    """Doc gia tri seed bat buoc tu cau_hinh.yaml de bao dam tinh tai lap.

    Tham so:
        cau_hinh: Tu dien cau hinh cua du an.

    Tra ve:
        So nguyen seed.

    Ngoai le:
        CauHinhError: Khi thieu seed hoac khong phai so nguyen.
    """
    if "seed" not in cau_hinh:
        raise CauHinhError("Thieu 'seed' trong cau_hinh.yaml.")
    return _kiem_tra_so_nguyen(cau_hinh["seed"], "seed")


def _lay_so_chu_so_tom_tat(cau_hinh: dict[str, Any]) -> int:
    """Doc so chu so thap phan lam tron cho tom_tat.json tu cau_hinh.yaml.

    Tham so:
        cau_hinh: Tu dien cau hinh cua du an.

    Tra ve:
        So nguyen khong am bieu thi so chu so thap phan.

    Ngoai le:
        CauHinhError: Khi thieu hoac sai kieu so_chu_so_thap_phan_tom_tat.
    """
    phan_tich = _lay_muc_dict(cau_hinh, "phan_tich")
    if "so_chu_so_thap_phan_tom_tat" not in phan_tich:
        raise CauHinhError(
            "Thieu 'phan_tich.so_chu_so_thap_phan_tom_tat' trong cau_hinh.yaml."
        )
    return _kiem_tra_so_nguyen(
        phan_tich["so_chu_so_thap_phan_tom_tat"],
        "phan_tich.so_chu_so_thap_phan_tom_tat",
        toi_thieu=0,
    )


def _lay_khoang_nam_bieu_do(cau_hinh: dict[str, Any]) -> tuple[int, int]:
    """Doc khoang nam ve bieu do bat buoc tu muc bieu_do cua cau_hinh.yaml.

    Tham so:
        cau_hinh: Tu dien cau hinh cua du an.

    Tra ve:
        Bo hai so nguyen (nam_bat_dau, nam_ket_thuc).

    Ngoai le:
        CauHinhError: Khi thieu khoa, sai kieu hoac nam_bat_dau > nam_ket_thuc.
    """
    bieu_do = _lay_muc_dict(cau_hinh, "bieu_do")
    if "nam_bat_dau" not in bieu_do or "nam_ket_thuc" not in bieu_do:
        raise CauHinhError(
            "Thieu 'bieu_do.nam_bat_dau' hoac 'bieu_do.nam_ket_thuc' trong cau_hinh.yaml."
        )
    nam_dau = _kiem_tra_so_nguyen(bieu_do["nam_bat_dau"], "bieu_do.nam_bat_dau")
    nam_cuoi = _kiem_tra_so_nguyen(bieu_do["nam_ket_thuc"], "bieu_do.nam_ket_thuc")
    if nam_dau > nam_cuoi:
        raise CauHinhError(
            f"Khoang nam bieu do khong hop le: {nam_dau} > {nam_cuoi}."
        )
    return nam_dau, nam_cuoi


def _lay_khoa_mua_json(cau_hinh: dict[str, Any]) -> dict[str, str]:
    """Doc anh xa ten mua sang khoa JSON tu phan_tich.khoa_mua_json.

    Tham so:
        cau_hinh: Tu dien cau hinh cua du an.

    Tra ve:
        Tu dien anh xa ten mua goc sang khoa ghi trong tom_tat.json.

    Ngoai le:
        CauHinhError: Khi thieu muc hoac thieu mua so voi phan_tich.thu_tu_mua.
    """
    phan_tich = _lay_muc_dict(cau_hinh, "phan_tich")
    bang_goc = phan_tich.get("khoa_mua_json")
    if not isinstance(bang_goc, dict) or not bang_goc:
        raise CauHinhError(
            "Thieu muc 'phan_tich.khoa_mua_json' hop le trong cau_hinh.yaml."
        )
    anh_xa = {
        _kiem_tra_chuoi(k, "phan_tich.khoa_mua_json"): _kiem_tra_chuoi(
            v, f"phan_tich.khoa_mua_json.{k}"
        )
        for k, v in bang_goc.items()
    }
    thu_tu_mua = phan_tich.get("thu_tu_mua")
    if isinstance(thu_tu_mua, list):
        thieu = [str(m) for m in thu_tu_mua if str(m).strip() not in anh_xa]
        if thieu:
            raise CauHinhError(
                "Muc 'phan_tich.khoa_mua_json' thieu anh xa cho: "
                + ", ".join(thieu)
                + "."
            )
    return anh_xa


def _lay_metadata_du_an(
    cau_hinh: dict[str, Any],
) -> tuple[str, list[str], str, list[dict[str, str]]]:
    """Doc thong tin nhom, thanh_vien, cau_hoi va nguon_du_lieu tu YAML.

    Tham so:
        cau_hinh: Tu dien cau hinh cua du an.

    Tra ve:
        Bo (nhom, thanh_vien, cau_hoi, nguon_du_lieu).

    Ngoai le:
        CauHinhError: Khi bat ky truong metadata nao thieu hoac sai cau truc.
    """
    nhom_raw = cau_hinh.get("nhom")
    if isinstance(nhom_raw, bool) or not isinstance(nhom_raw, (str, int)):
        raise CauHinhError("Thieu hoac sai kieu 'nhom' trong cau_hinh.yaml.")
    nhom = _kiem_tra_chuoi(str(nhom_raw), "nhom")

    thanh_vien_raw = cau_hinh.get("thanh_vien")
    if not isinstance(thanh_vien_raw, list) or not thanh_vien_raw:
        raise CauHinhError(
            "Thieu danh sach 'thanh_vien' khong rong trong cau_hinh.yaml."
        )
    thanh_vien = [
        _kiem_tra_chuoi(str(tv), "thanh_vien[]") for tv in thanh_vien_raw
    ]

    cau_hoi = _kiem_tra_chuoi(cau_hinh.get("cau_hoi"), "cau_hoi")

    nguon_raw = cau_hinh.get("nguon_du_lieu")
    if not isinstance(nguon_raw, list) or not nguon_raw:
        raise CauHinhError(
            "Thieu danh sach 'nguon_du_lieu' khong rong trong cau_hinh.yaml."
        )
    nguon_du_lieu: list[dict[str, str]] = []
    for idx, muc in enumerate(nguon_raw):
        if not isinstance(muc, dict):
            raise CauHinhError(
                f"Phan tu 'nguon_du_lieu[{idx}]' phai la tu dien."
            )
        nguon_du_lieu.append(
            {
                "ten": _kiem_tra_chuoi(muc.get("ten"), f"nguon_du_lieu[{idx}].ten"),
                "loai": _kiem_tra_chuoi(
                    muc.get("loai"), f"nguon_du_lieu[{idx}].loai"
                ),
                "duong_dan": _kiem_tra_chuoi(
                    muc.get("duong_dan"), f"nguon_du_lieu[{idx}].duong_dan"
                ),
            }
        )
    return nhom, thanh_vien, cau_hoi, nguon_du_lieu


def _kiem_tra_cau_hinh_chay(ql_cau_hinh: QuanLyCauHinh) -> None:
    """Xac minh toan bo khoa cau_hinh.yaml ma chay.py su dung truoc khi chay.

    Tham so:
        ql_cau_hinh: Doi tuong QuanLyCauHinh da doc tep YAML.

    Tra ve:
        Khong tra ve gia tri.

    Ngoai le:
        CauHinhError: Khi thieu bat ky khoa bat buoc nao trong cau_hinh.yaml.
    """
    cau_hinh = ql_cau_hinh.du_lieu
    for khoa in KHOA_DUONG_DAN_BAT_BUOC:
        _lay_duong_dan(ql_cau_hinh, khoa)
    for khoa in KHOA_TEP_BAT_BUOC:
        _lay_ten_tep(cau_hinh, khoa)
    _lay_encoding(cau_hinh)
    _lay_seed(cau_hinh)
    _lay_so_chu_so_tom_tat(cau_hinh)
    _lay_khoang_nam_bieu_do(cau_hinh)
    _lay_khoa_mua_json(cau_hinh)
    _lay_metadata_du_an(cau_hinh)
    phan_tich = _lay_muc_dict(cau_hinh, "phan_tich")
    if "nam_bat_dau_theo_thang" not in phan_tich:
        raise CauHinhError(
            "Thieu 'phan_tich.nam_bat_dau_theo_thang' trong cau_hinh.yaml."
        )
    _kiem_tra_so_nguyen(
        phan_tich["nam_bat_dau_theo_thang"], "phan_tich.nam_bat_dau_theo_thang"
    )


def _tao_cau_hinh_khoang_nam(
    cau_hinh_goc: dict[str, Any],
    nam_bat_dau: int,
    nam_ket_thuc: int,
) -> dict[str, Any]:
    """Tao ban sao cau hinh gioi han khoang nam theo bieu_do trong YAML.

    Tham so:
        cau_hinh_goc: Tu dien cau hinh goc.
        nam_bat_dau: Nam bat dau doc tu bieu_do.nam_bat_dau.
        nam_ket_thuc: Nam ket thuc doc tu bieu_do.nam_ket_thuc.

    Tra ve:
        Ban sao tu dien cau hinh da dieu chinh khoang nam cho buoc ve bieu do.

    Ngoai le:
        CauHinhError: Khi thieu hoac sai kieu phan_tich.nam_bat_dau_theo_thang.
    """
    ban_sao = copy.deepcopy(cau_hinh_goc)
    phan_tich = _lay_muc_dict(ban_sao, "phan_tich")
    nam_thang_goc = _kiem_tra_so_nguyen(
        phan_tich.get("nam_bat_dau_theo_thang"),
        "phan_tich.nam_bat_dau_theo_thang",
    )
    phan_tich["nam_bat_dau"] = nam_bat_dau
    phan_tich["nam_ket_thuc"] = nam_ket_thuc
    phan_tich["nam_bat_dau_theo_thang"] = min(
        max(nam_thang_goc, nam_bat_dau), nam_ket_thuc
    )
    return ban_sao


def _thiet_lap_nhat_ky(
    duong_dan_log: Path,
    encoding: str,
    ghi_de: bool,
) -> None:
    """Cau hinh logging ghi chi tiet ra tep nhat ky theo cau_hinh.yaml.

    Tham so:
        duong_dan_log: Duong dan tep nhat ky dau ra.
        encoding: Bang ma ky tu doc tu tham_so.encoding.
        ghi_de: True de tao moi tep nhat ky, False de ghi noi tiep.

    Tra ve:
        Khong tra ve gia tri.

    Ngoai le:
        Khong phat ngoai le.
    """
    duong_dan_log.parent.mkdir(parents=True, exist_ok=True)
    che_do = "w" if ghi_de else "a"
    root = logging.getLogger()
    root.setLevel(logging.INFO)

    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()

    bo_ghi = logging.FileHandler(duong_dan_log, mode=che_do, encoding=encoding)
    bo_ghi.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    root.addHandler(bo_ghi)


def _chuan_hoa_duong_dan_tuong_doi(duong_dan: Path) -> str:
    """Chuyen Path thanh chuoi duong dan tuong doi dang POSIX.

    Tham so:
        duong_dan: Doi tuong Path can chuan hoa.

    Tra ve:
        Chuoi duong dan tuong doi dung dau gach cheo '/'.

    Ngoai le:
        Khong phat ngoai le.
    """
    try:
        return duong_dan.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return duong_dan.as_posix()


def _gia_tri_so(gia_tri: Any, chu_so: int) -> float | None:
    """Chuyen gia tri so ve float Python lam tron; NaN/Inf tra ve None.

    Tham so:
        gia_tri: Gia tri can chuyen doi.
        chu_so: So chu so thap phan doc tu cau_hinh.yaml.

    Tra ve:
        So thuc Python da lam tron hoac None.

    Ngoai le:
        Khong phat ngoai le.
    """
    if gia_tri is None or pd.isna(gia_tri):
        return None
    so = float(gia_tri)
    if not np.isfinite(so):
        return None
    return round(so, chu_so)


def _gia_tri_nguyen(gia_tri: Any) -> int | None:
    """Chuyen gia tri so ve int Python; NA tra ve None.

    Tham so:
        gia_tri: Gia tri can chuyen doi.

    Tra ve:
        So nguyen Python hoac None.

    Ngoai le:
        Khong phat ngoai le.
    """
    if gia_tri is None or pd.isna(gia_tri):
        return None
    return int(gia_tri)


def _anh_xa_ten_mua(ten_mua: Any, khoa_mua_json: dict[str, str]) -> str:
    """Anh xa ten mua sang khoa JSON theo phan_tich.khoa_mua_json.

    Tham so:
        ten_mua: Ten mua doc tu bang ket qua phan tich.
        khoa_mua_json: Bang anh xa doc tu cau_hinh.yaml.

    Tra ve:
        Chuoi khoa mua tuong ung.

    Ngoai le:
        Khong phat ngoai le.
    """
    chuan = str(ten_mua).strip()
    return khoa_mua_json.get(chuan, chuan)


def _luu_bang_csv(
    bang: pd.DataFrame,
    duong_dan: Path,
    encoding: str,
) -> Path | None:
    """Luu DataFrame thanh tep CSV va ghi nhat ky so dong.

    Tham so:
        bang: Bang du lieu can xuat.
        duong_dan: Duong dan tep CSV dich.
        encoding: Bang ma ky tu ghi tep.

    Tra ve:
        Path toi tep CSV da luu hoac None neu bang rong.

    Ngoai le:
        Khong phat ngoai le.
    """
    if bang is None or bang.empty:
        NHAT_KY.warning("Bang '%s' rong, bo qua ghi CSV.", duong_dan)
        return None
    duong_dan.parent.mkdir(parents=True, exist_ok=True)
    bang.to_csv(duong_dan, index=False, encoding=encoding)
    NHAT_KY.info("Da luu bang '%s' (%d dong).", duong_dan, len(bang))
    return duong_dan


def _chuyen_json(gia_tri: Any, chu_so: int) -> Any:
    """Chuyen cac kieu NumPy/Pandas ve kieu Python ghi duoc vao JSON.

    Tham so:
        gia_tri: Doi tuong can chuyen doi.
        chu_so: So chu so thap phan lam tron doc tu cau_hinh.yaml.

    Tra ve:
        Gia tri hop le cho json.dump.

    Ngoai le:
        Khong phat ngoai le.
    """
    if gia_tri is None or pd.isna(gia_tri):
        return None
    if isinstance(gia_tri, np.integer):
        return int(gia_tri)
    if isinstance(gia_tri, np.floating):
        return _gia_tri_so(gia_tri, chu_so)
    if isinstance(gia_tri, np.bool_):
        return bool(gia_tri)
    if isinstance(gia_tri, pd.Timestamp):
        return gia_tri.isoformat()
    return str(gia_tri)


def _ghi_tom_tat_json(
    duong_dan_json: Path,
    noi_dung: dict[str, Any],
    so_chu_so: int,
) -> None:
    """Ghi tep tom_tat.json theo chuan UTF-8 voi bo chuyen doi kieu an toan.

    Tham so:
        duong_dan_json: Duong dan tep JSON dich.
        noi_dung: Tu dien noi dung can luu.
        so_chu_so: So chu so thap phan lam tron doc tu cau_hinh.yaml.

    Tra ve:
        Khong tra ve gia tri.

    Ngoai le:
        Khong phat ngoai le.
    """
    duong_dan_json.parent.mkdir(parents=True, exist_ok=True)
    duong_dan_json.write_text(
        json.dumps(
            noi_dung,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
            default=lambda x: _chuyen_json(x, so_chu_so),
        ),
        encoding="utf-8",
    )


def _ghi_nhat_ky_ly_do_loai(ten_nguon: str, tk_chi_tiet: dict[str, int]) -> None:
    """Ghi nhat ky so dong vao, so dong ra, so dong bi loai va ly do.

    Tham so:
        ten_nguon: Ten bo du lieu vua lam sach.
        tk_chi_tiet: Tu dien thong ke chi tiet tu BoLamSachCoSo.

    Tra ve:
        Khong tra ve gia tri.

    Ngoai le:
        Khong phat ngoai le.
    """
    vao = int(tk_chi_tiet.get("so_dong_vao", 0))
    ra = int(tk_chi_tiet.get("so_dong_ra", 0))
    loai = max(vao - ra, 0)
    cac_khoa_ly_do = (
        "so_dong_khu_vuc_loai",
        "gia_tri_thieu",
        "so_dong_ngoai_khoang_nam",
        "ban_ghi_trung",
        "so_dong_nguon_tong_hop_bo",
        "so_dong_phat_am_loai",
        "so_dong_sai_chi_so_loai",
        "so_dong_gdp_am_hoac_khong",
    )
    ly_do = [
        f"{k}={tk_chi_tiet[k]}"
        for k in cac_khoa_ly_do
        if tk_chi_tiet.get(k, 0) > 0
    ]
    mo_ta = ", ".join(ly_do) if ly_do else "khong_co"
    NHAT_KY.info(
        "[lam-sach] %s: vao=%d, ra=%d, bi_loai=%d (%s).",
        ten_nguon,
        vao,
        ra,
        loai,
        mo_ta,
    )


def giai_doan_nap(ql_cau_hinh: QuanLyCauHinh) -> dict[str, Any]:
    """Giai doan 1: Nap va kiem tra toan bo 3 nguon du lieu tho/bo dem.

    Tham so:
        ql_cau_hinh: Doi tuong QuanLyCauHinh da kiem tra.

    Tra ve:
        Tu dien chua 3 DataFrame tho.

    Ngoai le:
        LoiDuLieu: Khi tep thieu, rong, sai dinh dang hoac thieu cot bat buoc.
    """
    NHAT_KY.info("Bat dau giai doan: nap.")
    cau_hinh = ql_cau_hinh.du_lieu

    bo_nap_nam = BoNapEmberCsv.tu_cau_hinh(
        cau_hinh, khoa_duong_dan="san_luong_dien_theo_nam"
    )
    bo_nap_thang = BoNapEmberCsv.tu_cau_hinh(
        cau_hinh, khoa_duong_dan="san_luong_dien_theo_thang"
    )
    bo_nap_wb = BoNapWorldBankApi.tu_cau_hinh(cau_hinh)

    df_nam = bo_nap_nam.nap()
    df_thang = bo_nap_thang.nap()
    df_wb = bo_nap_wb.nap()

    tong_dong = len(df_nam) + len(df_thang) + len(df_wb)
    NHAT_KY.info(
        "[nap] Hoan tat: yearly=%d, monthly=%d, world_bank=%d, tong_vao=%d, "
        "bi_loai=0.",
        len(df_nam),
        len(df_thang),
        len(df_wb),
        tong_dong,
    )
    print("[xong] nap")
    return {
        "df_nam_tho": df_nam,
        "df_thang_tho": df_thang,
        "df_wb_tho": df_wb,
    }


def giai_doan_lam_sach(
    ql_cau_hinh: QuanLyCauHinh,
    du_lieu_nap: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Giai doan 2: Lam sach 3 nguon du lieu va luu vao thu muc interim.

    Tham so:
        ql_cau_hinh: Doi tuong QuanLyCauHinh da kiem tra.
        du_lieu_nap: Ket qua tu giai_doan_nap; neu None se tu nap lai.

    Tra ve:
        Tu dien chua 3 DataFrame sach, duong dan interim va thong ke lam sach.

    Ngoai le:
        LoiDuLieu: Khi du lieu dau vao rong, thieu cot hoac sai dinh dang.
    """
    NHAT_KY.info("Bat dau giai doan: lam-sach.")
    cau_hinh = ql_cau_hinh.du_lieu
    encoding = _lay_encoding(cau_hinh)

    if du_lieu_nap is None:
        bo_nap_nam = BoNapEmberCsv.tu_cau_hinh(
            cau_hinh, khoa_duong_dan="san_luong_dien_theo_nam"
        )
        bo_nap_thang = BoNapEmberCsv.tu_cau_hinh(
            cau_hinh, khoa_duong_dan="san_luong_dien_theo_thang"
        )
        bo_nap_wb = BoNapWorldBankApi.tu_cau_hinh(cau_hinh)
        df_nam_tho = bo_nap_nam.nap()
        df_thang_tho = bo_nap_thang.nap()
        df_wb_tho = bo_nap_wb.nap()
    else:
        df_nam_tho = du_lieu_nap["df_nam_tho"]
        df_thang_tho = du_lieu_nap["df_thang_tho"]
        df_wb_tho = du_lieu_nap["df_wb_tho"]

    bo_ls_nam = BoLamSachEmberNam(cau_hinh=ql_cau_hinh)
    bo_ls_thang = BoLamSachEmberThang(cau_hinh=ql_cau_hinh)
    bo_ls_wb = BoLamSachWorldBank(cau_hinh=ql_cau_hinh)

    df_nam_sach = bo_ls_nam.lam_sach(df_nam_tho)
    df_thang_sach = bo_ls_thang.lam_sach(df_thang_tho)
    df_wb_sach = bo_ls_wb.lam_sach(df_wb_tho)

    _ghi_nhat_ky_ly_do_loai("Ember Yearly", bo_ls_nam.thong_ke_chi_tiet)
    _ghi_nhat_ky_ly_do_loai("Ember Monthly", bo_ls_thang.thong_ke_chi_tiet)
    _ghi_nhat_ky_ly_do_loai("World Bank", bo_ls_wb.thong_ke_chi_tiet)

    tep_nam_sach = bo_ls_nam.luu_du_lieu(df_nam_sach)
    tep_thang_sach = bo_ls_thang.luu_du_lieu(df_thang_sach)
    tep_wb_sach = bo_ls_wb.luu_du_lieu(df_wb_sach)

    tk_nam = bo_ls_nam.thong_ke()
    tk_thang = bo_ls_thang.thong_ke()
    tk_wb = bo_ls_wb.thong_ke()

    so_dong_tho = int(len(df_nam_tho) + len(df_thang_tho) + len(df_wb_tho))
    so_dong_sach = int(len(df_nam_sach) + len(df_thang_sach) + len(df_wb_sach))
    thong_ke_tong_hop = {
        khoa: int(tk_nam[khoa] + tk_thang[khoa] + tk_wb[khoa])
        for khoa in (
            "gia_tri_thieu",
            "ban_ghi_trung",
            "kieu_sai",
            "danh_muc_chuan_hoa",
        )
    }

    thong_tin_interim = {
        "so_dong_tho": so_dong_tho,
        "so_dong_sach": so_dong_sach,
        "thong_ke_lam_sach": thong_ke_tong_hop,
    }
    thu_muc_interim = _lay_duong_dan(ql_cau_hinh, "interim")
    thu_muc_interim.mkdir(parents=True, exist_ok=True)
    tep_tk = thu_muc_interim / _lay_ten_tep(cau_hinh, "thong_ke_lam_sach")
    tep_tk.write_text(
        json.dumps(thong_tin_interim, ensure_ascii=False, indent=2),
        encoding=encoding,
    )
    NHAT_KY.info(
        "[lam-sach] Tong hop: vao=%d, ra=%d, bi_loai=%d.",
        so_dong_tho,
        so_dong_sach,
        max(so_dong_tho - so_dong_sach, 0),
    )
    print("[xong] lam-sach")
    return {
        "df_nam_sach": df_nam_sach,
        "df_thang_sach": df_thang_sach,
        "df_wb_sach": df_wb_sach,
        "tep_nam_sach": tep_nam_sach,
        "tep_thang_sach": tep_thang_sach,
        "tep_wb_sach": tep_wb_sach,
        "thong_tin_interim": thong_tin_interim,
    }


def _doc_du_lieu_interim(
    ql_cau_hinh: QuanLyCauHinh,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Doc 3 tep CSV sach va tep thong ke tu thu muc interim theo cau hinh.

    Tham so:
        ql_cau_hinh: Doi tuong QuanLyCauHinh da kiem tra.

    Tra ve:
        Bo (df_nam_sach, df_thang_sach, df_wb_sach, thong_tin_interim).

    Ngoai le:
        LoiTepKhongTonTai: Khi thieu tep trung gian hoac tep thong ke interim.
    """
    cau_hinh = ql_cau_hinh.du_lieu
    encoding = _lay_encoding(cau_hinh)
    thu_muc_interim = _lay_duong_dan(ql_cau_hinh, "interim")

    tep_nam = thu_muc_interim / _lay_ten_tep(cau_hinh, "ember_nam_sach")
    tep_thang = thu_muc_interim / _lay_ten_tep(cau_hinh, "ember_thang_sach")
    tep_wb = thu_muc_interim / _lay_ten_tep(cau_hinh, "world_bank_sach")
    tep_tk = thu_muc_interim / _lay_ten_tep(cau_hinh, "thong_ke_lam_sach")

    for tep in (tep_nam, tep_thang, tep_wb, tep_tk):
        if not tep.is_file():
            raise LoiTepKhongTonTai(
                f"Khong tim thay tep trung gian '{tep}'. "
                "Hay chay '--giai-doan lam-sach' truoc."
            )

    df_nam = pd.read_csv(tep_nam, encoding=encoding)
    df_thang = pd.read_csv(tep_thang, encoding=encoding)
    df_wb = pd.read_csv(tep_wb, encoding=encoding)
    thong_tin = json.loads(tep_tk.read_text(encoding=encoding))
    return df_nam, df_thang, df_wb, thong_tin


def _xay_dung_ket_qua_phang(
    pt_gdp: PhanTichNhomGdp,
    bang_co_cau_gdp: pd.DataFrame,
    tom_tat_gdp: dict[str, Any],
    bang_theo_nam: pd.DataFrame,
    tom_tat_mua: dict[str, Any],
    so_chu_so: int,
    khoa_mua_json: dict[str, str],
) -> dict[str, int | float | str]:
    """Tao tu dien ket_qua phang (moi khoa la so hoac chuoi) theo muc 5.4.

    Tham so:
        pt_gdp: Doi tuong PhanTichNhomGdp.
        bang_co_cau_gdp: Bang co cau nguon theo nhom GDP.
        tom_tat_gdp: Tu dien tom tat bien dong chenh lech GDP.
        bang_theo_nam: Bang thong ke co cau theo nam da sap xep tang dan.
        tom_tat_mua: Tu dien tom tat khac biet theo mua.
        so_chu_so: So chu so thap phan lam tron doc tu cau_hinh.yaml.
        khoa_mua_json: Bang anh xa ten mua sang khoa JSON tu cau_hinh.yaml.

    Tra ve:
        Tu dien mot cap gom cac con so va chuoi tra loi cau hoi phan tich.

    Ngoai le:
        Khong phat ngoai le.
    """
    nam_dau = bang_theo_nam.iloc[0]
    nam_cuoi = bang_theo_nam.iloc[-1]
    nhan_gdp = pt_gdp.nhan_nhom_gdp
    cap_mac_dinh = f"{nhan_gdp[-1]} - {nhan_gdp[0]}"

    ket_qua: dict[str, Any] = {
        "cap_so_sanh_gdp": str(tom_tat_gdp.get("cap_so_sanh_chinh", cap_mac_dinh)),
        "trung_vi_chenh_lech_gdp_diem_pt": _gia_tri_so(
            tom_tat_gdp.get("trung_vi_chenh_lech_diem_pt"), so_chu_so
        ),
        "chenh_lech_gdp_dau_ky_diem_pt": _gia_tri_so(
            tom_tat_gdp.get("chenh_lech_nam_dau_diem_pt"), so_chu_so
        ),
        "chenh_lech_gdp_cuoi_ky_diem_pt": _gia_tri_so(
            tom_tat_gdp.get("chenh_lech_nam_cuoi_diem_pt"), so_chu_so
        ),
        "nam_chenh_lech_gdp_cao_nhat": _gia_tri_nguyen(
            tom_tat_gdp.get("nam_chenh_lech_cao_nhat")
        ),
        "chenh_lech_gdp_cao_nhat_diem_pt": _gia_tri_so(
            tom_tat_gdp.get("chenh_lech_cao_nhat_diem_pt"), so_chu_so
        ),
        "thay_doi_thuy_dien_diem_pt": _gia_tri_so(
            nam_cuoi["ty_trong_thuy_dien_khu_vuc_pct"]
            - nam_dau["ty_trong_thuy_dien_khu_vuc_pct"],
            so_chu_so,
        ),
        "thay_doi_gio_diem_pt": _gia_tri_so(
            nam_cuoi["ty_trong_gio_khu_vuc_pct"]
            - nam_dau["ty_trong_gio_khu_vuc_pct"],
            so_chu_so,
        ),
        "thay_doi_mat_troi_diem_pt": _gia_tri_so(
            nam_cuoi["ty_trong_mat_troi_khu_vuc_pct"]
            - nam_dau["ty_trong_mat_troi_khu_vuc_pct"],
            so_chu_so,
        ),
        "thay_doi_hoa_thach_diem_pt": _gia_tri_so(
            nam_cuoi["ty_trong_hoa_thach_khu_vuc_pct"]
            - nam_dau["ty_trong_hoa_thach_khu_vuc_pct"],
            so_chu_so,
        ),
        "tai_tao_khu_vuc_cuoi_ky_pct": _gia_tri_so(
            nam_cuoi["ty_trong_tai_tao_khu_vuc_pct"], so_chu_so
        ),
        "hoa_thach_khu_vuc_cuoi_ky_pct": _gia_tri_so(
            nam_cuoi["ty_trong_hoa_thach_khu_vuc_pct"], so_chu_so
        ),
        "mua_tai_tao_cao_nhat": _anh_xa_ten_mua(
            tom_tat_mua.get("mua_tai_tao_cao_nhat", ""), khoa_mua_json
        ),
        "mua_tai_tao_thap_nhat": _anh_xa_ten_mua(
            tom_tat_mua.get("mua_tai_tao_thap_nhat", ""), khoa_mua_json
        ),
        "chenh_lech_tai_tao_giua_mua_diem_pt": _gia_tri_so(
            tom_tat_mua.get("chenh_lech_tai_tao_giua_mua_diem_pt"), so_chu_so
        ),
    }

    for idx, nhom in enumerate(nhan_gdp, start=1):
        dong = bang_co_cau_gdp.loc[bang_co_cau_gdp["gdp_tier"] == nhom]
        if not dong.empty:
            ket_qua[f"trung_vi_tai_tao_q{idx}_pct"] = _gia_tri_so(
                dong["renewable_trung_vi_pct"].iloc[0], so_chu_so
            )

    return {k: v for k, v in ket_qua.items() if v is not None}


def giai_doan_phan_tich(
    ql_cau_hinh: QuanLyCauHinh,
    thoi_diem_bat_dau: float,
    du_lieu_sach: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Giai doan 3: Tong hop, phan tich GDP/nam/mua, xuat bang CSV va JSON.

    Tham so:
        ql_cau_hinh: Doi tuong QuanLyCauHinh da kiem tra.
        thoi_diem_bat_dau: Moc thoi gian bat dau chay (perf_counter).
        du_lieu_sach: Ket qua tu giai_doan_lam_sach; neu None doc tu interim.

    Tra ve:
        Tu dien chua du lieu processed, bang ket qua va noi dung tom_tat.json.

    Ngoai le:
        LoiDuLieu: Khi thieu tep interim, du lieu rong hoac sai luoc do.
    """
    NHAT_KY.info("Bat dau giai doan: phan-tich.")
    cau_hinh = ql_cau_hinh.du_lieu
    encoding = _lay_encoding(cau_hinh)
    so_chu_so = _lay_so_chu_so_tom_tat(cau_hinh)
    khoa_mua_json = _lay_khoa_mua_json(cau_hinh)
    nhom, thanh_vien, cau_hoi, nguon_du_lieu = _lay_metadata_du_an(cau_hinh)

    if du_lieu_sach is None:
        df_nam_sach, df_thang_sach, df_wb_sach, thong_tin_interim = (
            _doc_du_lieu_interim(ql_cau_hinh)
        )
    else:
        df_nam_sach = du_lieu_sach["df_nam_sach"]
        df_thang_sach = du_lieu_sach["df_thang_sach"]
        df_wb_sach = du_lieu_sach["df_wb_sach"]
        thong_tin_interim = du_lieu_sach["thong_tin_interim"]

    thu_muc_processed = _lay_duong_dan(ql_cau_hinh, "processed")
    thu_muc_bang = _lay_duong_dan(ql_cau_hinh, "bang")
    duong_dan_json = _lay_duong_dan(ql_cau_hinh, "tom_tat")

    tong_hop = TongHopDienGdp(
        df_monthly=df_thang_sach,
        df_yearly=df_nam_sach,
        df_world_bank=df_wb_sach,
        config=ql_cau_hinh,
    )
    # Dung Ember Yearly de bao phu day du giai doan phan tich theo nam va GDP
    df_merged = tong_hop.tong_hop(tu_du_lieu_thang=False)
    tep_processed = thu_muc_processed / _lay_ten_tep(cau_hinh, "du_lieu_tong_hop")
    _luu_bang_csv(df_merged, tep_processed, encoding=encoding)

    pt_gdp = PhanTichNhomGdp(df_gdp=df_merged, cau_hinh=ql_cau_hinh)
    bang_trung_vi_gdp = pt_gdp.trung_vi_tai_tao_theo_nam()
    bang_chenh_lech_gdp = pt_gdp.chenh_lech_q4_q1_theo_nam()
    bang_co_cau_gdp = pt_gdp.so_sanh_co_cau_nguon_theo_nhom(theo_nam=False)
    tom_tat_gdp = pt_gdp.phan_tich_bien_dong_chenh_lech()

    pt_nam = PhanTichXuHuongNam(df_nam=df_merged, cau_hinh=ql_cau_hinh)
    bang_theo_nam = (
        pt_nam.thong_ke_co_cau_theo_nam()
        .sort_values("Year")
        .reset_index(drop=True)
    )
    bang_bien_dong_nam = pt_nam.tim_bien_dong_chu_y(bang_nam=bang_theo_nam)
    bang_so_sanh_qg = pt_nam.so_sanh_quoc_gia()
    bang_qg_tieu_bieu = pt_nam.chon_quoc_gia_tieu_bieu(bang_so_sanh_qg)

    pt_mua = PhanTichTheoMua(bo_tong_hop=tong_hop, config=ql_cau_hinh)
    kq_mua = pt_mua.chay_phan_tich(df=df_thang_sach, ghi_tep=False)
    bang_theo_mua = kq_mua["bang_theo_mua"]
    bang_theo_nam_mua = kq_mua["bang_theo_nam_mua"]
    tom_tat_mua = kq_mua["khac_biet"]

    cac_bang = {
        _lay_ten_tep(cau_hinh, "du_lieu_tong_hop"): df_merged,
        _lay_ten_tep(cau_hinh, "bang_trung_vi_gdp"): bang_trung_vi_gdp,
        _lay_ten_tep(cau_hinh, "bang_chenh_lech_gdp"): bang_chenh_lech_gdp,
        _lay_ten_tep(cau_hinh, "bang_co_cau_gdp"): bang_co_cau_gdp,
        _lay_ten_tep(cau_hinh, "bang_co_cau_nam"): bang_theo_nam,
        _lay_ten_tep(cau_hinh, "bang_bien_dong_nam"): bang_bien_dong_nam,
        _lay_ten_tep(cau_hinh, "bang_so_sanh_quoc_gia"): bang_so_sanh_qg,
        _lay_ten_tep(cau_hinh, "bang_quoc_gia_tieu_bieu"): bang_qg_tieu_bieu,
        _lay_ten_tep(cau_hinh, "bang_co_cau_mua"): bang_theo_mua,
        _lay_ten_tep(cau_hinh, "bang_xu_huong_mua_nam"): bang_theo_nam_mua,
    }
    ds_bang: list[str] = []
    for ten_tep, bang in cac_bang.items():
        da_luu = _luu_bang_csv(bang, thu_muc_bang / ten_tep, encoding=encoding)
        if da_luu is not None:
            ds_bang.append(_chuan_hoa_duong_dan_tuong_doi(da_luu))

    ds_hinh_cu: list[str] = []
    if duong_dan_json.is_file():
        try:
            cu = json.loads(duong_dan_json.read_text(encoding="utf-8"))
            if isinstance(cu, dict) and isinstance(cu.get("hinh"), list):
                ds_hinh_cu = [str(p) for p in cu["hinh"]]
        except (OSError, json.JSONDecodeError):
            ds_hinh_cu = []

    tom_tat = {
        "nhom": nhom,
        "thanh_vien": thanh_vien,
        "cau_hoi": cau_hoi,
        "nguon_du_lieu": nguon_du_lieu,
        "so_dong_tho": int(thong_tin_interim["so_dong_tho"]),
        "so_dong_sach": int(thong_tin_interim["so_dong_sach"]),
        "thong_ke_lam_sach": thong_tin_interim["thong_ke_lam_sach"],
        "ket_qua": _xay_dung_ket_qua_phang(
            pt_gdp=pt_gdp,
            bang_co_cau_gdp=bang_co_cau_gdp,
            tom_tat_gdp=tom_tat_gdp,
            bang_theo_nam=bang_theo_nam,
            tom_tat_mua=tom_tat_mua,
            so_chu_so=so_chu_so,
            khoa_mua_json=khoa_mua_json,
        ),
        "hinh": ds_hinh_cu,
        "bang": ds_bang,
        "seed": _lay_seed(cau_hinh),
        "phien_ban_python": platform.python_version(),
        "thoi_gian_chay_giay": round(
            time.perf_counter() - thoi_diem_bat_dau, so_chu_so
        ),
    }
    _ghi_tom_tat_json(duong_dan_json, tom_tat, so_chu_so)

    bc_gdp = pt_gdp.bao_cao_du_lieu_thieu
    NHAT_KY.info(
        "[phan-tich] Hoan tat: merged=%d dong, hop_le_gdp=%d, loai_gdp=%d "
        "(thieu_tier=%d, mau_so<=0=%d), so_bang=%d.",
        len(df_merged),
        bc_gdp.get("so_dong_hop_le", 0),
        max(bc_gdp.get("so_dong_vao", 0) - bc_gdp.get("so_dong_hop_le", 0), 0),
        bc_gdp.get("so_dong_thieu_hoac_sai_gdp_tier", 0),
        bc_gdp.get("so_dong_mau_so_khong_duong", 0),
        len(ds_bang),
    )
    print("[xong] phan-tich")
    return {
        "df_merged": df_merged,
        "df_thang_sach": df_thang_sach,
        "tom_tat": tom_tat,
    }


def giai_doan_bieu_do(
    ql_cau_hinh: QuanLyCauHinh,
    thoi_diem_bat_dau: float,
    du_lieu_phan_tich: dict[str, Any] | None = None,
) -> list[Path]:
    """Giai doan 4: Ve tat ca bieu do theo khoang nam trong bieu_do cua YAML.

    Tham so:
        ql_cau_hinh: Doi tuong QuanLyCauHinh da kiem tra.
        thoi_diem_bat_dau: Moc thoi gian bat dau chay (perf_counter).
        du_lieu_phan_tich: Ket qua tu giai_doan_phan_tich; neu None doc tu dia.

    Tra ve:
        Danh sach doi tuong Path tro toi cac tep PNG da xuat.

    Ngoai le:
        LoiDuLieu: Khi thieu tep du lieu processed/interim hoac du lieu rong.
    """
    NHAT_KY.info("Bat dau giai doan: bieu-do.")
    cau_hinh = ql_cau_hinh.du_lieu
    encoding = _lay_encoding(cau_hinh)
    so_chu_so = _lay_so_chu_so_tom_tat(cau_hinh)
    nam_dau_bd, nam_cuoi_bd = _lay_khoang_nam_bieu_do(cau_hinh)
    cau_hinh_bd = _tao_cau_hinh_khoang_nam(cau_hinh, nam_dau_bd, nam_cuoi_bd)

    if du_lieu_phan_tich is None:
        tep_processed = _lay_duong_dan(ql_cau_hinh, "processed") / _lay_ten_tep(
            cau_hinh, "du_lieu_tong_hop"
        )
        tep_thang = _lay_duong_dan(ql_cau_hinh, "interim") / _lay_ten_tep(
            cau_hinh, "ember_thang_sach"
        )
        for tep in (tep_processed, tep_thang):
            if not tep.is_file():
                raise LoiTepKhongTonTai(
                    f"Khong tim thay tep '{tep}'. "
                    "Hay chay '--giai-doan lam-sach' va '--giai-doan phan-tich' truoc."
                )
        df_merged = pd.read_csv(tep_processed, encoding=encoding)
        df_thang_sach = pd.read_csv(tep_thang, encoding=encoding)
    else:
        df_merged = du_lieu_phan_tich["df_merged"]
        df_thang_sach = du_lieu_phan_tich["df_thang_sach"]

    thu_muc_hinh = _lay_duong_dan(ql_cau_hinh, "hinh")
    thu_muc_hinh.mkdir(parents=True, exist_ok=True)

    # Tinh lai bang dau vao cho bieu do dung khoang nam bieu_do trong YAML
    pt_gdp_bd = PhanTichNhomGdp(df_gdp=df_merged, cau_hinh=cau_hinh_bd)
    bang_trung_vi_bd = pt_gdp_bd.trung_vi_tai_tao_theo_nam()
    bang_chenh_lech_bd = pt_gdp_bd.chenh_lech_q4_q1_theo_nam()
    bang_co_cau_bd = pt_gdp_bd.so_sanh_co_cau_nguon_theo_nhom(theo_nam=False)

    pt_nam_bd = PhanTichXuHuongNam(df_nam=df_merged, cau_hinh=cau_hinh_bd)
    bang_nam_bd = (
        pt_nam_bd.thong_ke_co_cau_theo_nam()
        .sort_values("Year")
        .reset_index(drop=True)
    )
    bang_qg_tieu_bieu_bd = pt_nam_bd.chon_quoc_gia_tieu_bieu(
        pt_nam_bd.so_sanh_quoc_gia()
    )

    tong_hop_bd = TongHopDienGdp(df_monthly=df_thang_sach, config=cau_hinh_bd)
    pt_mua_bd = PhanTichTheoMua(bo_tong_hop=tong_hop_bd, config=cau_hinh_bd)
    kq_mua_bd = pt_mua_bd.chay_phan_tich(df=df_thang_sach, ghi_tep=False)

    anh_gdp = ve_bieu_do_gdp(
        bang_trung_vi=bang_trung_vi_bd,
        bang_chenh_lech=bang_chenh_lech_bd,
        bang_co_cau=bang_co_cau_bd,
        thu_muc_ra=thu_muc_hinh,
        cau_hinh=cau_hinh_bd,
    )
    anh_nam = ve_bieu_do_nam(
        bang_nam=bang_nam_bd,
        bang_tieu_bieu=bang_qg_tieu_bieu_bd,
        thu_muc_ra=thu_muc_hinh,
        cau_hinh=cau_hinh_bd,
    )
    anh_mua = ve_bieu_do_mua(
        bang_theo_mua=kq_mua_bd["bang_theo_mua"],
        bang_theo_nam_mua=kq_mua_bd["bang_theo_nam_mua"],
        thu_muc_ra=thu_muc_hinh,
        config=cau_hinh_bd,
    )
    tat_ca_hinh = anh_gdp + anh_nam + anh_mua

    duong_dan_json = _lay_duong_dan(ql_cau_hinh, "tom_tat")
    if duong_dan_json.is_file():
        tom_tat = json.loads(duong_dan_json.read_text(encoding="utf-8"))
        tom_tat["hinh"] = [_chuan_hoa_duong_dan_tuong_doi(p) for p in tat_ca_hinh]
        tom_tat["thoi_gian_chay_giay"] = round(
            time.perf_counter() - thoi_diem_bat_dau, so_chu_so
        )
        _ghi_tom_tat_json(duong_dan_json, tom_tat, so_chu_so)

    NHAT_KY.info(
        "[bieu-do] Hoan tat (%d-%d): vao_merged=%d, hop_le_nam=%d, "
        "so_hinh_xuat=%d.",
        nam_dau_bd,
        nam_cuoi_bd,
        len(df_merged),
        len(pt_nam_bd),
        len(tat_ca_hinh),
    )
    print("[xong] bieu-do")
    return tat_ca_hinh


def _phan_tich_tham_so(argv: list[str] | None = None) -> argparse.Namespace:
    """Phan tich tham so dong lenh bang argparse theo muc 5.3.

    Tham so:
        argv: Danh sach tham so dong lenh; None de doc tu sys.argv.

    Tra ve:
        Doi tuong Namespace chua giai_doan va cau_hinh.

    Ngoai le:
        SystemExit: Khi nguoi dung truyen gia tri --giai-doan khong hop le.
    """
    bo_doc = argparse.ArgumentParser(
        description="Chuong trinh phan tich co cau nguon dien va nhom GDP."
    )
    bo_doc.add_argument(
        "--giai-doan",
        choices=CAC_GIAI_DOAN,
        default="tat-ca",
        help="Giai doan can chay: nap, lam-sach, phan-tich, bieu-do, tat-ca.",
    )
    bo_doc.add_argument(
        "--cau-hinh",
        default="cau_hinh.yaml",
        help="Duong dan toi tep cau_hinh.yaml (mac dinh: cau_hinh.yaml).",
    )
    return bo_doc.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Dieu phoi chay tung giai doan hoac toan bo quy trinh phan tich.

    Tham so:
        argv: Danh sach tham so dong lenh; None de doc tu sys.argv.

    Tra ve:
        Ma thoat 0 khi hoan thanh khong co loi.

    Ngoai le:
        CauHinhError: Khi tep cau hinh khong ton tai hoac thieu/sai khoa.
        LoiDuLieu: Khi du lieu dau vao hoac trung gian co loi.
    """
    thoi_diem_bat_dau = time.perf_counter()
    tham_so = _phan_tich_tham_so(argv)

    ql_cau_hinh = QuanLyCauHinh(tham_so.cau_hinh)
    _kiem_tra_cau_hinh_chay(ql_cau_hinh)
    cau_hinh = ql_cau_hinh.du_lieu

    seed = _lay_seed(cau_hinh)
    random.seed(seed)
    np.random.seed(seed)

    duong_dan_log = _lay_duong_dan(ql_cau_hinh, "nhat_ky")
    encoding = _lay_encoding(cau_hinh)
    ghi_de_log = tham_so.giai_doan in {"tat-ca", "nap"}
    _thiet_lap_nhat_ky(duong_dan_log, encoding=encoding, ghi_de=ghi_de_log)

    NHAT_KY.info(
        "Khoi chay chay.py | giai_doan=%s | cau_hinh=%s | seed=%d | python=%s",
        tham_so.giai_doan,
        tham_so.cau_hinh,
        seed,
        platform.python_version(),
    )

    if tham_so.giai_doan == "nap":
        giai_doan_nap(ql_cau_hinh)
    elif tham_so.giai_doan == "lam-sach":
        giai_doan_lam_sach(ql_cau_hinh)
    elif tham_so.giai_doan == "phan-tich":
        giai_doan_phan_tich(ql_cau_hinh, thoi_diem_bat_dau)
    elif tham_so.giai_doan == "bieu-do":
        giai_doan_bieu_do(ql_cau_hinh, thoi_diem_bat_dau)
    else:
        kq_nap = giai_doan_nap(ql_cau_hinh)
        kq_lam_sach = giai_doan_lam_sach(ql_cau_hinh, du_lieu_nap=kq_nap)
        kq_phan_tich = giai_doan_phan_tich(
            ql_cau_hinh,
            thoi_diem_bat_dau,
            du_lieu_sach=kq_lam_sach,
        )
        giai_doan_bieu_do(
            ql_cau_hinh,
            thoi_diem_bat_dau,
            du_lieu_phan_tich=kq_phan_tich,
        )

    NHAT_KY.info(
        "Hoan thanh giai_doan=%s trong %.2f giay.",
        tham_so.giai_doan,
        time.perf_counter() - thoi_diem_bat_dau,
    )
    return 0


if __name__ == "__main__":
    try:
        MA_THOAT = main()
    except (CauHinhError, LoiDuLieu) as loi:
        NHAT_KY.error("Loi thuc thi: %s", loi)
        print(f"[loi] {loi}", file=sys.stderr)
        sys.exit(1)
    except Exception as loi:
        NHAT_KY.exception("Loi khong xac dinh trong qua trinh chay.")
        print(f"[loi] Khong the hoan thanh: {loi}", file=sys.stderr)
        sys.exit(1)
    sys.exit(MA_THOAT)