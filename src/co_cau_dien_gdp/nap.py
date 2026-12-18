"""Cac lop va ham nap du lieu cho du an (CSV Ember va World Bank API)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

import pandas as pd
from pandas.errors import EmptyDataError, ParserError

from .lop_co_so import (
    BoNapDuLieu,
    LoiDinhDangDuLieu,
    LoiDuLieuRong,
    LoiKetNoiApi,
    LoiTepKhongTonTai,
    LoiThieuCot,
)

NHAT_KY = logging.getLogger(__name__)

# Cac cot co ban luon co trong tep CSV Ember (ca Monthly va Yearly)
COT_BAT_BUOC_EMBER_CHUNG: tuple[str, ...] = (
    "Area",
    "ISO 3 code",
    "Area type",
    "Electricity source",
    "Is aggregated source",
    "Generation (TWh)",
    "Share of generation (%)",
)

# Tep Ember phai co it nhat mot trong hai cot thoi gian nay
COT_THOI_GIAN_EMBER: tuple[str, ...] = ("Date", "Year")

# Anh xa tu khoa tep trong cau_hinh.yaml sang khoa danh sach cot bat buoc
ANH_XA_KHOA_COT_EMBER: dict[str, str] = {
    "san_luong_dien_theo_thang": "ember_thang_goc",
    "san_luong_dien_theo_nam": "ember_nam_goc",
}

# Cac cot bat buoc sau khi lam phang du lieu tu World Bank API
COT_BAT_BUOC_WORLD_BANK: tuple[str, ...] = (
    "countryiso3code",
    "country_name",
    "indicator_id",
    "date",
    "value",
)

URL_MAC_DINH_WORLD_BANK = (
    "https://api.worldbank.org/v2/country/all/indicator/NY.GDP.PCAP.PP.KD"
)


class BoNapEmberCsv(BoNapDuLieu):
    """Bo nap du lieu CSV tu nguon Ember (ho tro ca Monthly va Yearly).

    Tham so:
        duong_dan: Duong dan toi tep CSV Ember.
        encoding: Bang ma ky tu dung de doc tep, mac dinh la "utf-8".
        cot_bat_buoc: Danh sach ten cot bat buoc phai co trong tep.

    Tra ve:
        Doi tuong BoNapEmberCsv.

    Ngoai le:
        Khong phat ngoai le khi khoi tao.
    """

    def __init__(
        self,
        duong_dan: str | Path,
        encoding: str = "utf-8",
        cot_bat_buoc: list[str] | None = None,
    ) -> None:
        """Khoi tao bo nap CSV Ember voi cac tham so kiem tra.

        Tham so:
            duong_dan: Duong dan toi tep CSV Ember.
            encoding: Bang ma ky tu cua tep, mac dinh "utf-8".
            cot_bat_buoc: Danh sach cot bat buoc; neu None se dung bo cot chuan.

        Tra ve:
            Khong tra ve gia tri.

        Ngoai le:
            Khong phat ngoai le khi khoi tao.
        """
        super().__init__(duong_dan=duong_dan)
        self._encoding = encoding
        if cot_bat_buoc is None:
            self._cot_bat_buoc = list(COT_BAT_BUOC_EMBER_CHUNG)
            self._kiem_tra_cot_thoi_gian = True
        else:
            self._cot_bat_buoc = list(cot_bat_buoc)
            self._kiem_tra_cot_thoi_gian = False

    @property
    def encoding(self) -> str:
        """Tra ve bang ma ky tu dang duoc dung de doc tep CSV.

        Tham so:
            Khong co tham so.

        Tra ve:
            Ten bang ma ky tu, vi du "utf-8".

        Ngoai le:
            Khong phat ngoai le.
        """
        return self._encoding

    @property
    def cot_bat_buoc(self) -> list[str]:
        """Tra ve ban sao danh sach cac cot bat buoc phai co trong tep.

        Tham so:
            Khong co tham so.

        Tra ve:
            Danh sach ten cac cot bat buoc.

        Ngoai le:
            Khong phat ngoai le.
        """
        return list(self._cot_bat_buoc)

    @classmethod
    def tu_cau_hinh(
        cls,
        cau_hinh: dict[str, object],
        khoa_duong_dan: str = "san_luong_dien_theo_thang",
    ) -> BoNapEmberCsv:
        """Tao BoNapEmberCsv tu tu dien cau hinh doc tu cau_hinh.yaml.

        Ho tro cau truc chuan cua cau_hinh.yaml (`duong_dan.raw` +
        `tep_du_lieu[khoa_duong_dan]` + `cot`) va ca cau truc gian luoc
        (`du_lieu[khoa_duong_dan]`).

        Tham so:
            cau_hinh: Tu dien cau hinh cua du an.
            khoa_duong_dan: Ten khoa tep trong `tep_du_lieu` (mac dinh
                "san_luong_dien_theo_thang") hoac trong `du_lieu`.

        Tra ve:
            Doi tuong BoNapEmberCsv da gan duong dan, encoding va cot bat buoc.

        Ngoai le:
            LoiDinhDangDuLieu: Khi khong tim thay khoa duong dan trong cau hinh.
        """
        muc_duong_dan = cau_hinh.get("duong_dan")
        muc_tep = cau_hinh.get("tep_du_lieu")
        muc_du_lieu = cau_hinh.get("du_lieu")

        duong_dan: Path | None = None
        if isinstance(muc_tep, dict) and khoa_duong_dan in muc_tep:
            thu_muc_raw = "data/raw"
            if isinstance(muc_duong_dan, dict) and "raw" in muc_duong_dan:
                thu_muc_raw = str(muc_duong_dan["raw"])
            duong_dan = Path(thu_muc_raw) / str(muc_tep[khoa_duong_dan])
        elif isinstance(muc_du_lieu, dict) and khoa_duong_dan in muc_du_lieu:
            duong_dan = Path(str(muc_du_lieu[khoa_duong_dan]))

        if duong_dan is None:
            raise LoiDinhDangDuLieu(
                f"Khong tim thay khoa '{khoa_duong_dan}' trong cau hinh."
            )

        encoding = "utf-8"
        muc_tham_so = cau_hinh.get("tham_so")
        if isinstance(muc_tham_so, dict) and "encoding" in muc_tham_so:
            encoding = str(muc_tham_so["encoding"])

        cot_bat_buoc: list[str] | None = None
        muc_cot = cau_hinh.get("cot")
        khoa_cot = ANH_XA_KHOA_COT_EMBER.get(khoa_duong_dan)
        if isinstance(muc_cot, dict) and khoa_cot and khoa_cot in muc_cot:
            danh_sach = muc_cot[khoa_cot]
            if isinstance(danh_sach, list):
                cot_bat_buoc = [str(cot) for cot in danh_sach]
        elif isinstance(muc_tham_so, dict) and "cot_bat_buoc_ember" in muc_tham_so:
            danh_sach = muc_tham_so["cot_bat_buoc_ember"]
            if isinstance(danh_sach, list):
                cot_bat_buoc = [str(cot) for cot in danh_sach]

        return cls(duong_dan=duong_dan, encoding=encoding, cot_bat_buoc=cot_bat_buoc)

    @staticmethod
    def kiem_tra_cot(
        df: pd.DataFrame,
        cot_bat_buoc: list[str],
        ten_tep: str = "",
    ) -> None:
        """Kiem tra bang du lieu co du cac cot bat buoc hay khong.

        Tham so:
            df: Bang du lieu can kiem tra.
            cot_bat_buoc: Danh sach ten cot phai co mat trong df.
            ten_tep: Ten tep de ghi ro trong thong bao loi.

        Tra ve:
            Khong tra ve gia tri neu hop le.

        Ngoai le:
            LoiThieuCot: Khi co it nhat mot cot bat buoc khong co trong df.
        """
        cot_bi_thieu = [cot for cot in cot_bat_buoc if cot not in df.columns]
        if cot_bi_thieu:
            nhan_tep = f"Tep '{ten_tep}'" if ten_tep else "Bang du lieu"
            danh_sach = ", ".join(cot_bi_thieu)
            raise LoiThieuCot(f"{nhan_tep} thieu cac cot bat buoc: {danh_sach}.")

    def _kiem_tra_tep_dau_vao(self) -> None:
        """Kiem tra tep ton tai, dung duoi .csv va khong rong 0 byte."""
        if not self._duong_dan.exists():
            raise LoiTepKhongTonTai(
                f"Khong tim thay tep du lieu CSV: '{self._duong_dan}'."
            )

        if not self._duong_dan.is_file():
            raise LoiTepKhongTonTai(
                f"Duong dan '{self._duong_dan}' khong phai la tep tin hop le."
            )

        if self._duong_dan.suffix.lower() != ".csv":
            raise LoiDinhDangDuLieu(
                f"Tep '{self._duong_dan}' khong co dinh dang .csv."
            )

        if self._duong_dan.stat().st_size == 0:
            raise LoiDuLieuRong(
                f"Tep CSV '{self._duong_dan}' bi rong (0 byte)."
            )

    def _xac_dinh_encoding_thuc_te(self) -> str:
        """Kiem tra byte dau tep de xu ly UTF-8 BOM va xac minh encoding."""
        with open(self._duong_dan, "rb") as tep_nhi_phan:
            dau_tep = tep_nhi_phan.read(4)

        encoding_doc = self._encoding
        if self._encoding.lower() in {"utf-8", "utf8"} and dau_tep.startswith(
            b"\xef\xbb\xbf"
        ):
            encoding_doc = "utf-8-sig"

        try:
            with open(self._duong_dan, "r", encoding=encoding_doc) as tep_van_ban:
                tep_van_ban.read(65536)
        except (UnicodeDecodeError, LookupError) as loi:
            raise LoiDinhDangDuLieu(
                f"Tep '{self._duong_dan}' sai bang ma ky tu '{self._encoding}'."
            ) from loi

        return encoding_doc

    def _doc_bang_csv(self, encoding_doc: str) -> pd.DataFrame:
        """Doc tep CSV thanh DataFrame va bat cac loi dinh dang cua pandas."""
        try:
            df = pd.read_csv(self._duong_dan, encoding=encoding_doc)
        except EmptyDataError as loi:
            raise LoiDuLieuRong(
                f"Tep CSV '{self._duong_dan}' khong co du lieu de doc."
            ) from loi
        except (ParserError, UnicodeDecodeError, OSError) as loi:
            raise LoiDinhDangDuLieu(
                f"Tep '{self._duong_dan}' sai dinh dang CSV: {loi}"
            ) from loi

        if df.empty:
            raise LoiDuLieuRong(
                f"Tep CSV '{self._duong_dan}' chi co tieu de, khong co dong du lieu."
            )

        return df

    def _kiem_tra_cau_truc_va_dinh_dang(self, df: pd.DataFrame) -> None:
        """Kiem tra ten cot bat buoc, cot thoi gian va dinh dang thoi gian."""
        ten_tep = str(self._duong_dan)
        self.kiem_tra_cot(df=df, cot_bat_buoc=self._cot_bat_buoc, ten_tep=ten_tep)

        if self._kiem_tra_cot_thoi_gian:
            co_cot_thoi_gian = any(cot in df.columns for cot in COT_THOI_GIAN_EMBER)
            if not co_cot_thoi_gian:
                raise LoiThieuCot(
                    f"Tep '{ten_tep}' thieu cot thoi gian ('Date' hoac 'Year')."
                )

        if "Date" in df.columns:
            ngay_hop_le = pd.to_datetime(df["Date"], format="mixed", errors="coerce")
            if ngay_hop_le.isna().all():
                raise LoiDinhDangDuLieu(
                    f"Tep '{ten_tep}', cot 'Date' khong chua gia tri ngay hop le."
                )

        if "Year" in df.columns:
            nam_hop_le = pd.to_numeric(df["Year"], errors="coerce")
            if nam_hop_le.isna().all():
                raise LoiDinhDangDuLieu(
                    f"Tep '{ten_tep}', cot 'Year' khong chua gia tri nam hop le."
                )

    def nap(self) -> pd.DataFrame:
        """Doc tep CSV Ember, kiem tra dinh dang/cot va tra ve DataFrame.

        Tham so:
            Khong co tham so.

        Tra ve:
            Bang du lieu tho doc tu tep CSV Ember (khong sua tep goc).

        Ngoai le:
            LoiTepKhongTonTai: Khi tep khong ton tai hoac khong phai tep.
            LoiDuLieuRong: Khi tep rong hoac khong co dong du lieu.
            LoiDinhDangDuLieu: Khi tep sai duoi, sai encoding hoac sai dinh dang.
            LoiThieuCot: Khi bang du lieu thieu cot bat buoc.
        """
        NHAT_KY.info("Bat dau nap du lieu tu %r", self)
        self._kiem_tra_tep_dau_vao()
        encoding_doc = self._xac_dinh_encoding_thuc_te()
        df = self._doc_bang_csv(encoding_doc=encoding_doc)
        self._kiem_tra_cau_truc_va_dinh_dang(df=df)
        NHAT_KY.info(
            "Da nap xong tep '%s': %d dong, %d cot (encoding=%s).",
            self._duong_dan,
            len(df),
            len(df.columns),
            encoding_doc,
        )
        return df


# Ten goi tuong thich nguoc
NapCSV = BoNapEmberCsv


class BoNapWorldBankApi(BoNapDuLieu):
    """Bo nap du lieu GDP binh quan dau nguoi PPP tu World Bank REST API.

    Tham so:
        duong_dan: Duong dan tep bo dem (vi du data/external/...) hoac URL API.
        url_goc: Dia chi endpoint goc cua World Bank API v2.
        nam_bat_dau: Nam bat dau loc du lieu (None neu lay tat ca cac nam).
        nam_ket_thuc: Nam ket thuc loc du lieu (None neu lay tat ca cac nam).
        source: Ma nguon du lieu tren World Bank (mac dinh 2 - WDI).
        per_page: So ban ghi toi da tren moi trang khi phan trang.
        timeout_giay: Thoi gian cho toi da cho moi yeu cau HTTP (giay).
        so_lan_thu_lai: So lan thu goi lai khi gap loi ket noi tam thoi.
        encoding: Bang ma ky tu dung cho tep bo dem, mac dinh "utf-8".
        cot_bat_buoc: Danh sach ten cot bat buoc phai co trong bang ket qua.

    Tra ve:
        Doi tuong BoNapWorldBankApi.

    Ngoai le:
        LoiDinhDangDuLieu: Khi tham so phan trang, timeout hoac khoang nam khong hop le.
    """

    def __init__(
        self,
        duong_dan: str | Path,
        url_goc: str = URL_MAC_DINH_WORLD_BANK,
        nam_bat_dau: int | None = 2000,
        nam_ket_thuc: int | None = 2025,
        source: int = 2,
        per_page: int = 1000,
        timeout_giay: int = 30,
        so_lan_thu_lai: int = 3,
        encoding: str = "utf-8",
        cot_bat_buoc: list[str] | None = None,
    ) -> None:
        """Khoi tao bo nap World Bank API voi cac tham so phan trang va ket noi.

        Tham so:
            duong_dan: Duong dan tep bo dem hoac URL API.
            url_goc: Endpoint goc cua World Bank API.
            nam_bat_dau: Nam bat dau truy van.
            nam_ket_thuc: Nam ket thuc truy van.
            source: Ma nguon du lieu World Bank.
            per_page: So ban ghi moi trang.
            timeout_giay: Thoi gian cho HTTP tinh bang giay.
            so_lan_thu_lai: So lan thu toi da khi gap loi mang/5xx.
            encoding: Bang ma ky tu tep bo dem.
            cot_bat_buoc: Danh sach cot bat buoc; None de dung bo cot chuan.

        Tra ve:
            Khong tra ve gia tri.

        Ngoai le:
            LoiDinhDangDuLieu: Khi gia tri tham so cau hinh khong hop le.
        """
        duong_dan_chuoi = str(duong_dan).strip()
        la_url_api = duong_dan_chuoi.startswith(("http://", "https://"))
        if la_url_api:
            url_goc = duong_dan_chuoi

        super().__init__(duong_dan=duong_dan)
        self._la_url_api = la_url_api

        if per_page <= 0:
            raise LoiDinhDangDuLieu("Tham so 'per_page' phai la so nguyen duong.")
        if timeout_giay <= 0:
            raise LoiDinhDangDuLieu("Tham so 'timeout_giay' phai lon hon 0.")
        if so_lan_thu_lai < 1:
            raise LoiDinhDangDuLieu("Tham so 'so_lan_thu_lai' phai lon hon hoac bang 1.")
        if (
            nam_bat_dau is not None
            and nam_ket_thuc is not None
            and nam_bat_dau > nam_ket_thuc
        ):
            raise LoiDinhDangDuLieu(
                f"Khoang nam khong hop le: nam_bat_dau ({nam_bat_dau}) > "
                f"nam_ket_thuc ({nam_ket_thuc})."
            )

        self._url_goc = url_goc
        self._nam_bat_dau = nam_bat_dau
        self._nam_ket_thuc = nam_ket_thuc
        self._source = source
        self._per_page = per_page
        self._timeout_giay = timeout_giay
        self._so_lan_thu_lai = so_lan_thu_lai
        self._encoding = encoding
        self._cot_bat_buoc = (
            list(COT_BAT_BUOC_WORLD_BANK)
            if cot_bat_buoc is None
            else list(cot_bat_buoc)
        )

    @property
    def url_goc(self) -> str:
        """Tra ve dia chi endpoint goc cua World Bank API.

        Tham so:
            Khong co tham so.

        Tra ve:
            Chuoi URL endpoint goc.

        Ngoai le:
            Khong phat ngoai le.
        """
        return self._url_goc

    @property
    def per_page(self) -> int:
        """Tra ve so ban ghi tren moi trang khi goi API.

        Tham so:
            Khong co tham so.

        Tra ve:
            So nguyen duong bieu thi kich thuoc trang.

        Ngoai le:
            Khong phat ngoai le.
        """
        return self._per_page

    @property
    def timeout_giay(self) -> int:
        """Tra ve thoi gian cho toi da cho moi yeu cau HTTP.

        Tham so:
            Khong co tham so.

        Tra ve:
            So giay cho toi da.

        Ngoai le:
            Khong phat ngoai le.
        """
        return self._timeout_giay

    @property
    def cot_bat_buoc(self) -> list[str]:
        """Tra ve ban sao danh sach ten cot bat buoc cua du lieu World Bank.

        Tham so:
            Khong co tham so.

        Tra ve:
            Danh sach ten cot bat buoc.

        Ngoai le:
            Khong phat ngoai le.
        """
        return list(self._cot_bat_buoc)

    def __repr__(self) -> str:
        """Tra ve chuoi bieu dien ngan gon cua BoNapWorldBankApi.

        Tham so:
            Khong co tham so.

        Tra ve:
            Chuoi mo ta ten lop, duong dan bo dem va URL API.

        Ngoai le:
            Khong phat ngoai le.
        """
        return (
            f"{self.__class__.__name__}("
            f"duong_dan='{self._duong_dan}', url_goc='{self._url_goc}')"
        )

    @classmethod
    def tu_cau_hinh(cls, cau_hinh: dict[str, object]) -> BoNapWorldBankApi:
        """Tao BoNapWorldBankApi tu tu dien cau hinh doc tu cau_hinh.yaml.

        Tham so:
            cau_hinh: Tu dien cau hinh cua du an.

        Tra ve:
            Doi tuong BoNapWorldBankApi da gan tham so tu cau hinh.

        Ngoai le:
            LoiDinhDangDuLieu: Khi thieu muc 'world_bank_api' hoac khoa bat buoc.
        """
        muc_api = cau_hinh.get("world_bank_api")
        if not isinstance(muc_api, dict):
            raise LoiDinhDangDuLieu(
                "Khong tim thay muc 'world_bank_api' hop le trong cau hinh."
            )

        url_goc = muc_api.get("url_goc")
        duong_dan_bo_dem = muc_api.get("duong_dan_bo_dem")
        if not url_goc or not duong_dan_bo_dem:
            raise LoiDinhDangDuLieu(
                "Muc 'world_bank_api' phai co du 'url_goc' va 'duong_dan_bo_dem'."
            )

        muc_tham_so = cau_hinh.get("tham_so")
        encoding = "utf-8"
        if isinstance(muc_tham_so, dict) and "encoding" in muc_tham_so:
            encoding = str(muc_tham_so["encoding"])

        cot_bat_buoc = None
        if isinstance(muc_api.get("cot_bat_buoc"), list):
            cot_bat_buoc = [str(cot) for cot in muc_api["cot_bat_buoc"]]

        return cls(
            duong_dan=str(duong_dan_bo_dem),
            url_goc=str(url_goc),
            nam_bat_dau=(
                int(muc_api["nam_bat_dau"])
                if muc_api.get("nam_bat_dau") is not None
                else None
            ),
            nam_ket_thuc=(
                int(muc_api["nam_ket_thuc"])
                if muc_api.get("nam_ket_thuc") is not None
                else None
            ),
            source=int(muc_api.get("source", 2)),
            per_page=int(muc_api.get("per_page", 1000)),
            timeout_giay=int(muc_api.get("timeout_giay", 30)),
            so_lan_thu_lai=int(muc_api.get("so_lan_thu_lai", 3)),
            encoding=encoding,
            cot_bat_buoc=cot_bat_buoc,
        )

    def _tao_url_trang(self, trang: int) -> str:
        """Ghep cac tham so truy van va so trang vao URL goc."""
        tach_url = urllib_parse.urlsplit(self._url_goc)
        tham_so = dict(urllib_parse.parse_qsl(tach_url.query))
        tham_so.pop("fbclid", None)
        tham_so["format"] = "json"
        tham_so["source"] = str(self._source)
        tham_so["per_page"] = str(self._per_page)
        tham_so["page"] = str(trang)
        if self._nam_bat_dau is not None and self._nam_ket_thuc is not None:
            tham_so["date"] = f"{self._nam_bat_dau}:{self._nam_ket_thuc}"
        chuoi_truy_van = urllib_parse.urlencode(tham_so)
        return urllib_parse.urlunsplit(
            (tach_url.scheme, tach_url.netloc, tach_url.path, chuoi_truy_van, "")
        )

    def _tai_noi_dung_trang(self, url_trang: str, trang: int) -> bytes:
        """Gui yeu cau HTTP GET lay noi dung tho cua mot trang, co thu lai."""
        yeu_cau = urllib_request.Request(
            url_trang, headers={"User-Agent": "co-cau-dien-gdp/1.0"}
        )
        loi_cuoi: Exception | None = None

        for lan_thu in range(1, self._so_lan_thu_lai + 1):
            try:
                with urllib_request.urlopen(
                    yeu_cau, timeout=self._timeout_giay
                ) as phan_hoi:
                    ma_trang_thai = getattr(phan_hoi, "status", 200)
                    if ma_trang_thai != 200:
                        raise LoiKetNoiApi(
                            f"World Bank API tra ve ma HTTP {ma_trang_thai} "
                            f"tai trang {trang}."
                        )
                    return phan_hoi.read()
            except urllib_error.HTTPError as loi:
                if 400 <= loi.code < 500:
                    raise LoiKetNoiApi(
                        f"World Bank API bao loi HTTP {loi.code} tai trang {trang}: "
                        f"{loi.reason}"
                    ) from loi
                loi_cuoi = loi
                NHAT_KY.warning(
                    "Loi HTTP %s tai trang %d (lan thu %d/%d).",
                    loi.code, trang, lan_thu, self._so_lan_thu_lai,
                )
            except (urllib_error.URLError, TimeoutError, OSError) as loi:
                loi_cuoi = loi
                NHAT_KY.warning(
                    "Loi ket noi World Bank API tai trang %d (lan thu %d/%d): %s",
                    trang, lan_thu, self._so_lan_thu_lai, loi,
                )

        raise LoiKetNoiApi(
            f"Khong the ket noi World Bank API tai trang {trang} sau "
            f"{self._so_lan_thu_lai} lan thu: {loi_cuoi}"
        ) from loi_cuoi

    def _goi_mot_trang(self, trang: int) -> object:
        """Lay mot trang du lieu tu World Bank API va giai ma JSON."""
        url_trang = self._tao_url_trang(trang=trang)
        du_lieu_tho = self._tai_noi_dung_trang(url_trang=url_trang, trang=trang)
        try:
            return json.loads(du_lieu_tho.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as loi:
            raise LoiDinhDangDuLieu(
                f"Phan hoi World Bank API tai trang {trang} khong phai JSON hop le."
            ) from loi

    @staticmethod
    def _kiem_tra_phan_hoi_api(
        phan_hoi: object,
        trang: int,
    ) -> tuple[dict[str, object], list[dict[str, object]]]:
        """Xac minh cau truc [metadata, records] va bat loi nghiep vu cua API."""
        if not isinstance(phan_hoi, list) or len(phan_hoi) == 0:
            raise LoiDinhDangDuLieu(
                f"Phan hoi World Bank API tai trang {trang} khong dung dang danh sach."
            )

        phan_dau = phan_hoi[0]
        if isinstance(phan_dau, dict) and "message" in phan_dau:
            chi_tiet = phan_dau["message"]
            raise LoiKetNoiApi(
                f"World Bank API tra ve thong bao loi tai trang {trang}: {chi_tiet}"
            )

        if len(phan_hoi) < 2 or not isinstance(phan_dau, dict):
            raise LoiDinhDangDuLieu(
                f"Phan hoi World Bank API tai trang {trang} thieu metadata hoac du lieu."
            )

        if "pages" not in phan_dau:
            raise LoiDinhDangDuLieu(
                f"Metadata World Bank API tai trang {trang} thieu truong 'pages'."
            )

        ban_ghi = phan_hoi[1]
        if ban_ghi is None:
            raise LoiDuLieuRong(
                f"World Bank API khong tra ve ban ghi nao tai trang {trang}."
            )

        if not isinstance(ban_ghi, list):
            raise LoiDinhDangDuLieu(
                f"Danh sach ban ghi World Bank API tai trang {trang} khong hop le."
            )

        if any(not isinstance(dong, dict) for dong in ban_ghi):
            raise LoiDinhDangDuLieu(
                f"Co ban ghi khong phai doi tuong JSON trong trang {trang}."
            )

        return phan_dau, ban_ghi

    def tai_du_lieu_tho_api(self) -> list[dict[str, object]]:
        """Goi World Bank API qua tat ca cac trang va gom toan bo ban ghi JSON.

        Tham so:
            Khong co tham so.

        Tra ve:
            Danh sach tat ca cac ban ghi JSON thu thap duoc qua cac trang.

        Ngoai le:
            LoiKetNoiApi: Khi loi mang, timeout, HTTP loi hoac API tra thong bao loi.
            LoiDinhDangDuLieu: Khi JSON hong hoac sai cau truc [metadata, records].
            LoiDuLieuRong: Khi khong thu thap duoc ban ghi nao.
        """
        NHAT_KY.info("Bat dau goi World Bank API tu %r", self)
        phan_hoi_dau = self._goi_mot_trang(trang=1)
        metadata_dau, ban_ghi_dau = self._kiem_tra_phan_hoi_api(
            phan_hoi=phan_hoi_dau, trang=1
        )

        try:
            tong_so_trang = int(metadata_dau["pages"])
        except (TypeError, ValueError) as loi:
            raise LoiDinhDangDuLieu(
                "Gia tri 'pages' trong metadata World Bank API khong hop le."
            ) from loi

        if tong_so_trang <= 0 or not ban_ghi_dau:
            raise LoiDuLieuRong("World Bank API tra ve 0 trang hoac 0 ban ghi.")

        tat_ca_ban_ghi: list[dict[str, object]] = list(ban_ghi_dau)
        NHAT_KY.info(
            "Trang 1/%d: nhan %d ban ghi tu World Bank API.",
            tong_so_trang,
            len(ban_ghi_dau),
        )

        for trang in range(2, tong_so_trang + 1):
            phan_hoi_trang = self._goi_mot_trang(trang=trang)
            _, ban_ghi_trang = self._kiem_tra_phan_hoi_api(
                phan_hoi=phan_hoi_trang, trang=trang
            )
            tat_ca_ban_ghi.extend(ban_ghi_trang)
            NHAT_KY.info(
                "Trang %d/%d: nhan %d ban ghi (tong tam thoi: %d).",
                trang,
                tong_so_trang,
                len(ban_ghi_trang),
                len(tat_ca_ban_ghi),
            )

        if not tat_ca_ban_ghi:
            raise LoiDuLieuRong("Khong thu thap duoc ban ghi nao tu World Bank API.")

        NHAT_KY.info(
            "Hoan tat thu thap World Bank API: %d trang, %d ban ghi.",
            tong_so_trang,
            len(tat_ca_ban_ghi),
        )
        return tat_ca_ban_ghi

    @staticmethod
    def lam_phang_ban_ghi(ban_ghi: list[dict[str, object]]) -> pd.DataFrame:
        """Chuyen danh sach ban ghi JSON long nhau cua World Bank thanh DataFrame.

        Tham so:
            ban_ghi: Danh sach tu dien ban ghi lay tu phan tu thu hai cua API.

        Tra ve:
            Bang pandas DataFrame phang voi cac cot chuan hoa.

        Ngoai le:
            LoiDuLieuRong: Khi danh sach ban ghi rong.
            LoiDinhDangDuLieu: Khi co phan tu khong phai tu dien hop le.
        """
        if not ban_ghi:
            raise LoiDuLieuRong("Danh sach ban ghi World Bank rong, khong the chuyen doi.")

        cac_dong: list[dict[str, object]] = []
        for dong in ban_ghi:
            if not isinstance(dong, dict):
                raise LoiDinhDangDuLieu(
                    "Ban ghi World Bank khong dung dinh dang tu dien JSON."
                )

            quoc_gia = dong.get("country")
            chi_so = dong.get("indicator")
            country_id = quoc_gia.get("id") if isinstance(quoc_gia, dict) else None
            country_name = quoc_gia.get("value") if isinstance(quoc_gia, dict) else None
            indicator_id = chi_so.get("id") if isinstance(chi_so, dict) else None
            indicator_name = chi_so.get("value") if isinstance(chi_so, dict) else None

            cac_dong.append(
                {
                    "country_id": country_id,
                    "country_name": country_name,
                    "countryiso3code": dong.get("countryiso3code"),
                    "indicator_id": indicator_id,
                    "indicator_name": indicator_name,
                    "date": dong.get("date"),
                    "value": dong.get("value"),
                    "unit": dong.get("unit"),
                    "obs_status": dong.get("obs_status"),
                    "decimal": dong.get("decimal"),
                }
            )

        return pd.DataFrame(cac_dong)

    def _kiem_tra_bang_world_bank(self, df: pd.DataFrame, nhan_nguon: str) -> None:
        """Kiem tra bang khong rong, du cot bat buoc va khong toan gia tri thieu."""
        if df.empty:
            raise LoiDuLieuRong(f"Nguon du lieu '{nhan_nguon}' khong co dong du lieu.")

        BoNapEmberCsv.kiem_tra_cot(
            df=df,
            cot_bat_buoc=self._cot_bat_buoc,
            ten_tep=nhan_nguon,
        )

        if "date" in df.columns:
            nam_hop_le = pd.to_numeric(df["date"], errors="coerce")
            if nam_hop_le.isna().all():
                raise LoiDinhDangDuLieu(
                    f"Nguon '{nhan_nguon}', cot 'date' toan gia tri thieu hoac sai kieu."
                )

        if "value" in df.columns:
            gia_tri_so = pd.to_numeric(df["value"], errors="coerce")
            if gia_tri_so.isna().all():
                raise LoiDinhDangDuLieu(
                    f"Nguon '{nhan_nguon}', cot 'value' toan gia tri thieu hoac sai kieu."
                )

        if "countryiso3code" in df.columns:
            ma_quoc_gia = df["countryiso3code"].dropna().astype(str).str.strip()
            if (ma_quoc_gia == "").all():
                raise LoiDinhDangDuLieu(
                    f"Nguon '{nhan_nguon}', cot 'countryiso3code' toan gia tri thieu."
                )

    def tai_va_chuyen_doi(self) -> pd.DataFrame:
        """Goi API nhieu trang, lam phang JSON thanh DataFrame va kiem tra schema.

        Tham so:
            Khong co tham so.

        Tra ve:
            Bang du lieu World Bank phang dang pandas DataFrame (khong ghi tep).

        Ngoai le:
            LoiKetNoiApi: Khi loi mang, HTTP loi hoac API tra thong bao loi.
            LoiDinhDangDuLieu: Khi phan hoi sai dinh dang hoac cot toan gia tri thieu.
            LoiDuLieuRong: Khi khong co ban ghi nao.
            LoiThieuCot: Khi thieu cot bat buoc.
        """
        ban_ghi = self.tai_du_lieu_tho_api()
        df = self.lam_phang_ban_ghi(ban_ghi=ban_ghi)
        self._kiem_tra_bang_world_bank(df=df, nhan_nguon=self._url_goc)
        return df

    def luu_bo_dem(
        self,
        df: pd.DataFrame,
        duong_dan_luu: str | Path | None = None,
    ) -> Path:
        """Luu DataFrame World Bank vao tep bo dem (CSV hoac JSON) tai data/external/.

        Tham so:
            df: Bang du lieu World Bank da lam phang.
            duong_dan_luu: Duong dan tep dich; neu None se dung `self.duong_dan`.

        Tra ve:
            Doi tuong Path tro toi tep bo dem vua ghi.

        Ngoai le:
            LoiDinhDangDuLieu: Khi duong dan dich la URL hoac sai duoi tep (.csv/.json).
            LoiDuLieuRong: Khi bang du lieu can luu bi rong.
            LoiThieuCot: Khi bang du lieu thieu cot bat buoc.
        """
        if duong_dan_luu is None:
            if self._la_url_api:
                raise LoiDinhDangDuLieu(
                    "Khong the luu bo dem vao URL; hay truyen duong dan tep hop le."
                )
            dich = self._duong_dan
        else:
            if str(duong_dan_luu).strip().startswith(("http://", "https://")):
                raise LoiDinhDangDuLieu(
                    "Khong the luu bo dem vao URL; hay truyen duong dan tep hop le."
                )
            dich = Path(duong_dan_luu)

        duoi_tep = dich.suffix.lower()
        if duoi_tep not in {".csv", ".json"}:
            raise LoiDinhDangDuLieu(
                f"Tep bo dem '{dich}' phai co phan mo rong .csv hoac .json."
            )

        self._kiem_tra_bang_world_bank(df=df, nhan_nguon=str(dich))
        dich.parent.mkdir(parents=True, exist_ok=True)

        if duoi_tep == ".csv":
            df.to_csv(dich, index=False, encoding=self._encoding)
        else:
            df.to_json(dich, orient="records", force_ascii=False, indent=2)

        NHAT_KY.info(
            "Da luu bo dem World Bank tai '%s': %d dong, %d cot.",
            dich,
            len(df),
            len(df.columns),
        )
        return dich

    def tai_va_luu_bo_dem(self) -> Path:
        """Tai toan bo du lieu tu World Bank API va luu vao tep bo dem offline.

        Tham so:
            Khong co tham so.

        Tra ve:
            Doi tuong Path tro toi tep bo dem da luu.

        Ngoai le:
            LoiKetNoiApi: Khi goi API that bai.
            LoiDinhDangDuLieu: Khi du lieu hoac duong dan luu sai dinh dang.
            LoiDuLieuRong: Khi API khong tra ve du lieu.
            LoiThieuCot: Khi bang ket qua thieu cot bat buoc.
        """
        df = self.tai_va_chuyen_doi()
        return self.luu_bo_dem(df=df)

    def _doc_bo_dem_csv(self) -> pd.DataFrame:
        """Doc tep bo dem CSV World Bank va xu ly loi ma hoa/dinh dang."""
        with open(self._duong_dan, "rb") as tep_nhi_phan:
            dau_tep = tep_nhi_phan.read(4)

        encoding_doc = self._encoding
        if self._encoding.lower() in {"utf-8", "utf8"} and dau_tep.startswith(
            b"\xef\xbb\xbf"
        ):
            encoding_doc = "utf-8-sig"

        try:
            df = pd.read_csv(self._duong_dan, encoding=encoding_doc)
        except EmptyDataError as loi:
            raise LoiDuLieuRong(
                f"Tep bo dem CSV '{self._duong_dan}' khong co du lieu."
            ) from loi
        except (ParserError, UnicodeDecodeError, LookupError, OSError) as loi:
            raise LoiDinhDangDuLieu(
                f"Tep bo dem CSV '{self._duong_dan}' sai dinh dang hoac encoding: {loi}"
            ) from loi
        return df

    def _doc_bo_dem_json(self) -> pd.DataFrame:
        """Doc tep bo dem JSON (khuon [metadata, records] hoac danh sach phang)."""
        try:
            noi_dung = self._duong_dan.read_text(encoding=self._encoding)
            du_lieu = json.loads(noi_dung)
        except (UnicodeDecodeError, json.JSONDecodeError, OSError) as loi:
            raise LoiDinhDangDuLieu(
                f"Tep bo dem JSON '{self._duong_dan}' khong hop le: {loi}"
            ) from loi

        if (
            isinstance(du_lieu, list)
            and len(du_lieu) >= 2
            and isinstance(du_lieu[0], dict)
            and "pages" in du_lieu[0]
        ):
            _, ban_ghi = self._kiem_tra_phan_hoi_api(phan_hoi=du_lieu, trang=1)
            return self.lam_phang_ban_ghi(ban_ghi=ban_ghi)

        if isinstance(du_lieu, list):
            if not du_lieu:
                raise LoiDuLieuRong(f"Tep bo dem JSON '{self._duong_dan}' bi rong.")
            if any(not isinstance(dong, dict) for dong in du_lieu):
                raise LoiDinhDangDuLieu(
                    f"Tep bo dem JSON '{self._duong_dan}' chua phan tu khong hop le."
                )
            if "country" in du_lieu[0] and isinstance(du_lieu[0]["country"], dict):
                return self.lam_phang_ban_ghi(ban_ghi=du_lieu)
            return pd.DataFrame(du_lieu)

        raise LoiDinhDangDuLieu(
            f"Tep bo dem JSON '{self._duong_dan}' phai co cau truc danh sach."
        )

    def _doc_tu_bo_dem(self) -> pd.DataFrame:
        """Doc du lieu offline tu tep bo dem World Bank (.csv hoac .json)."""
        if not self._duong_dan.exists():
            raise LoiTepKhongTonTai(
                f"Khong tim thay tep bo dem World Bank: '{self._duong_dan}'."
            )
        if not self._duong_dan.is_file():
            raise LoiTepKhongTonTai(
                f"Duong dan '{self._duong_dan}' khong phai la tep tin hop le."
            )
        if self._duong_dan.stat().st_size == 0:
            raise LoiDuLieuRong(
                f"Tep bo dem World Bank '{self._duong_dan}' bi rong (0 byte)."
            )

        duoi_tep = self._duong_dan.suffix.lower()
        if duoi_tep == ".csv":
            df = self._doc_bo_dem_csv()
        elif duoi_tep == ".json":
            df = self._doc_bo_dem_json()
        else:
            raise LoiDinhDangDuLieu(
                f"Tep bo dem '{self._duong_dan}' khong co dinh dang .csv hoac .json."
            )

        self._kiem_tra_bang_world_bank(df=df, nhan_nguon=str(self._duong_dan))
        NHAT_KY.info(
            "Da nap du lieu World Bank tu bo dem '%s': %d dong, %d cot.",
            self._duong_dan,
            len(df),
            len(df.columns),
        )
        return df

    def nap(self) -> pd.DataFrame:
        """Nap du lieu World Bank tu URL API hoac tu tep bo dem offline (khong ghi tep).

        Tham so:
            Khong co tham so.

        Tra ve:
            Bang du lieu World Bank phang dang pandas DataFrame.

        Ngoai le:
            LoiTepKhongTonTai: Khi tep bo dem khong ton tai hoac la thu muc.
            LoiKetNoiApi: Khi goi API that bai.
            LoiDinhDangDuLieu: Khi du lieu sai dinh dang hoac cot toan gia tri thieu.
            LoiDuLieuRong: Khi nguon du lieu khong co ban ghi nao.
            LoiThieuCot: Khi bang du lieu thieu cot bat buoc.
        """
        if self._la_url_api:
            return self.tai_va_chuyen_doi()
        return self._doc_tu_bo_dem()


def _la_tep_csv_world_bank(duong_dan: Path) -> bool:
    """Kiem tra nhanh dong tieu de cua tep CSV de nhan dien bo dem World Bank."""
    if not duong_dan.exists() or not duong_dan.is_file():
        return False
    if duong_dan.suffix.lower() != ".csv" or duong_dan.stat().st_size == 0:
        return False
    try:
        with open(duong_dan, "r", encoding="utf-8-sig") as tep:
            dong_dau = tep.readline().strip()
    except (UnicodeDecodeError, OSError):
        return False
    cac_cot = {cot.strip().strip('"') for cot in dong_dau.split(",")}
    return "countryiso3code" in cac_cot or "indicator_id" in cac_cot


def _tao_bo_nap(duong_dan: str | Path) -> BoNapDuLieu:
    """Chon lop bo nap phu hop (World Bank API/bo dem hoac CSV Ember)."""
    duong_dan_chuoi = str(duong_dan).strip()
    if duong_dan_chuoi.startswith(("http://", "https://")):
        return BoNapWorldBankApi(duong_dan=duong_dan_chuoi)

    duong_dan_tep = Path(duong_dan)
    if duong_dan_tep.suffix.lower() == ".json" or _la_tep_csv_world_bank(duong_dan_tep):
        return BoNapWorldBankApi(duong_dan=duong_dan_tep)

    return BoNapEmberCsv(duong_dan=duong_dan_tep)


def nap_du_lieu(duong_dan: str | Path) -> pd.DataFrame:
    """Ham cong khai nap du lieu tu nguon Ember CSV hoac World Bank API/bo dem.

    Tham so:
        duong_dan: Duong dan tep nguon (.csv, .json) hoac URL World Bank API.

    Tra ve:
        Bang du lieu tho dang pandas DataFrame (khong ghi tep).

    Ngoai le:
        LoiTepKhongTonTai: Khi tep khong ton tai.
        LoiKetNoiApi: Khi goi World Bank API that bai.
        LoiDuLieuRong: Khi nguon du lieu rong.
        LoiDinhDangDuLieu: Khi tep/phan hoi sai dinh dang hoac encoding.
        LoiThieuCot: Khi bang du lieu thieu cot bat buoc.
    """
    bo_nap = _tao_bo_nap(duong_dan=duong_dan)
    return bo_nap.nap()
