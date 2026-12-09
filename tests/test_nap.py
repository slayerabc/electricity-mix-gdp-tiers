"""Bo kiem thu cho chuc nang nap du lieu CSV Ember va World Bank API."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from urllib import error as urllib_error
from urllib import parse as urllib_parse

import pandas as pd
import pytest

THU_MUC_GOC = Path(__file__).resolve().parents[1]
THU_MUC_SRC = THU_MUC_GOC / "src"
if str(THU_MUC_SRC) not in sys.path:
    sys.path.insert(0, str(THU_MUC_SRC))

from co_cau_dien_gdp.nap import nap_du_lieu  # noqa: E402
from co_cau_dien_gdp.lop_co_so import (  # noqa: E402
    LoiDinhDangDuLieu,
    LoiDuLieuRong,
    LoiKetNoiApi,
    LoiTepKhongTonTai,
    LoiThieuCot,
)
from co_cau_dien_gdp.nap import BoNapEmberCsv, BoNapWorldBankApi  # noqa: E402

THU_MUC_MAU = Path(__file__).resolve().parent / "du_lieu_mau"
TEP_MONTHLY_MAU = THU_MUC_MAU / "ember_monthly_mau.csv"
TEP_YEARLY_MAU = THU_MUC_MAU / "ember_yearly_mau.csv"
TEP_WB_TRANG_1 = THU_MUC_MAU / "wb_gdp_trang_1.json"
TEP_WB_TRANG_2 = THU_MUC_MAU / "wb_gdp_trang_2.json"
TEP_WB_BO_DEM_MAU = THU_MUC_MAU / "wb_gdp_bo_dem_mau.csv"


def _tinh_sha256(duong_dan: Path) -> str:
    """Tinh ma bam SHA-256 cua tep de kiem tra tinh nguyen ven."""
    return hashlib.sha256(duong_dan.read_bytes()).hexdigest()


def test_nap_du_lieu_csv_monthly_hop_le() -> None:
    """Doc thanh cong tep mau Ember Monthly va kiem tra cau truc co ban."""
    df = nap_du_lieu(TEP_MONTHLY_MAU)

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 34
    assert len(df.columns) == 23
    assert "Date" in df.columns
    assert "Türkiye" in set(df["Area"])


def test_nap_du_lieu_csv_yearly_hop_le() -> None:
    """Doc thanh cong tep mau Ember Yearly va kiem tra cot Year."""
    df = nap_du_lieu(TEP_YEARLY_MAU)

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 35
    assert "Year" in df.columns
    assert "Germany" in set(df["Area"])


def test_nap_du_lieu_khong_thay_doi_tep_goc() -> None:
    """Dam bao ham nap_du_lieu khong sua doi mot byte nao cua tep goc."""
    ma_bam_truoc = _tinh_sha256(TEP_MONTHLY_MAU)
    _ = nap_du_lieu(TEP_MONTHLY_MAU)
    ma_bam_sau = _tinh_sha256(TEP_MONTHLY_MAU)

    assert ma_bam_truoc == ma_bam_sau


def test_nap_du_lieu_encoding_utf8_bom(tmp_path: Path) -> None:
    """Doc dung tep CSV co UTF-8 BOM va ten cot dau khong dinh ky tu la."""
    noi_dung = TEP_MONTHLY_MAU.read_text(encoding="utf-8")
    tep_bom = tmp_path / "ember_bom.csv"
    tep_bom.write_text(noi_dung, encoding="utf-8-sig")

    df = nap_du_lieu(tep_bom)

    assert df.columns[0] == "Area"
    assert len(df) == 34


def test_nap_du_lieu_tep_khong_ton_tai(tmp_path: Path) -> None:
    """Phat LoiTepKhongTonTai khi truyen duong dan khong ton tai."""
    tep_khong_co = tmp_path / "khong_ton_tai.csv"

    with pytest.raises(LoiTepKhongTonTai):
        nap_du_lieu(tep_khong_co)


def test_nap_du_lieu_duong_dan_la_thu_muc(tmp_path: Path) -> None:
    """Phat LoiTepKhongTonTai khi duong dan la thu muc thay vi tep CSV."""
    with pytest.raises(LoiTepKhongTonTai):
        nap_du_lieu(tmp_path)


def test_nap_du_lieu_sai_duoi_tep(tmp_path: Path) -> None:
    """Phat LoiDinhDangDuLieu khi tep khong co phan mo rong .csv."""
    tep_txt = tmp_path / "du_lieu.txt"
    tep_txt.write_text("noi dung bat ky", encoding="utf-8")

    with pytest.raises(LoiDinhDangDuLieu):
        nap_du_lieu(tep_txt)


def test_nap_du_lieu_sai_encoding(tmp_path: Path) -> None:
    """Phat LoiDinhDangDuLieu khi tep chua byte khong hop le voi UTF-8."""
    tep_loi_ma = tmp_path / "sai_encoding.csv"
    tep_loi_ma.write_bytes(b"\xff\xfeArea,Year\nAustria,2024\n")

    with pytest.raises(LoiDinhDangDuLieu):
        nap_du_lieu(tep_loi_ma)


def test_nap_du_lieu_bang_rong_khong_byte(tmp_path: Path) -> None:
    """Phat LoiDuLieuRong khi tep CSV co kich thuoc 0 byte."""
    tep_rong = tmp_path / "rong.csv"
    tep_rong.write_bytes(b"")

    with pytest.raises(LoiDuLieuRong):
        nap_du_lieu(tep_rong)


def test_nap_du_lieu_bang_rong_chi_co_tieu_de(tmp_path: Path) -> None:
    """Phat LoiDuLieuRong khi tep CSV chi co dong tieu de, 0 dong du lieu."""
    dong_tieu_de = TEP_MONTHLY_MAU.read_text(encoding="utf-8").splitlines()[0]
    tep_chi_tieu_de = tmp_path / "chi_tieu_de.csv"
    tep_chi_tieu_de.write_text(dong_tieu_de + "\n", encoding="utf-8")

    with pytest.raises(LoiDuLieuRong):
        nap_du_lieu(tep_chi_tieu_de)


def test_nap_du_lieu_thieu_cot_bat_buoc(tmp_path: Path) -> None:
    """Phat LoiThieuCot khi tep CSV thieu mot cot bat buoc (Generation (TWh))."""
    df_mau = pd.read_csv(TEP_MONTHLY_MAU)
    df_thieu = df_mau.drop(columns=["Generation (TWh)"])
    tep_thieu_cot = tmp_path / "thieu_cot.csv"
    df_thieu.to_csv(tep_thieu_cot, index=False)

    with pytest.raises(LoiThieuCot, match="Generation \\(TWh\\)"):
        nap_du_lieu(tep_thieu_cot)


def test_nap_du_lieu_thieu_cot_thoi_gian(tmp_path: Path) -> None:
    """Phat LoiThieuCot khi tep CSV thieu ca cot Date lan cot Year."""
    df_mau = pd.read_csv(TEP_MONTHLY_MAU)
    df_thieu_thoi_gian = df_mau.drop(columns=["Date"])
    tep_thieu = tmp_path / "thieu_thoi_gian.csv"
    df_thieu_thoi_gian.to_csv(tep_thieu, index=False)

    with pytest.raises(LoiThieuCot):
        nap_du_lieu(tep_thieu)


def test_nap_du_lieu_sai_dinh_dang_ngay(tmp_path: Path) -> None:
    """Phat LoiDinhDangDuLieu khi cot Date khong chua gia tri ngay hop le."""
    df_mau = pd.read_csv(TEP_MONTHLY_MAU).head(3).copy()
    df_mau["Date"] = "khong_phai_ngay"
    tep_sai_ngay = tmp_path / "sai_ngay.csv"
    df_mau.to_csv(tep_sai_ngay, index=False)

    with pytest.raises(LoiDinhDangDuLieu, match="Date"):
        nap_du_lieu(tep_sai_ngay)


def test_bo_nap_ember_tu_cau_hinh_chuan_monthly() -> None:
    """Kiem tra tu_cau_hinh khop cau truc cau_hinh.yaml moi cho tep Monthly."""
    cau_hinh_moi = {
        "duong_dan": {"raw": str(THU_MUC_MAU)},
        "tep_du_lieu": {"san_luong_dien_theo_thang": "ember_monthly_mau.csv"},
        "cot": {
            "ember_thang_goc": [
                "Area",
                "ISO 3 code",
                "Date",
                "Area type",
                "Electricity source",
                "Is aggregated source",
                "Generation (TWh)",
            ]
        },
    }
    bo_nap = BoNapEmberCsv.tu_cau_hinh(
        cau_hinh_moi, khoa_duong_dan="san_luong_dien_theo_thang"
    )

    assert bo_nap.duong_dan == TEP_MONTHLY_MAU
    assert "Date" in bo_nap.cot_bat_buoc
    assert len(bo_nap.nap()) == 34


def test_bo_nap_ember_tu_cau_hinh_chuan_yearly() -> None:
    """Kiem tra tu_cau_hinh khop cau truc cau_hinh.yaml moi cho tep Yearly."""
    cau_hinh_moi = {
        "duong_dan": {"raw": str(THU_MUC_MAU)},
        "tep_du_lieu": {"san_luong_dien_theo_nam": "ember_yearly_mau.csv"},
        "cot": {
            "ember_nam_goc": [
                "Area",
                "ISO 3 code",
                "Year",
                "Area type",
                "Electricity source",
                "Is aggregated source",
                "Generation (TWh)",
            ]
        },
    }
    bo_nap = BoNapEmberCsv.tu_cau_hinh(
        cau_hinh_moi, khoa_duong_dan="san_luong_dien_theo_nam"
    )

    assert bo_nap.duong_dan == TEP_YEARLY_MAU
    assert "Year" in bo_nap.cot_bat_buoc
    assert len(bo_nap.nap()) == 35


def test_bo_nap_ember_tu_cau_hinh_va_phuong_thuc_dac_biet() -> None:
    """Kiem tra classmethod tu_cau_hinh, property, __repr__ va __eq__."""
    cau_hinh_gia = {
        "du_lieu": {"ember_monthly": str(TEP_MONTHLY_MAU)},
        "tham_so": {"encoding": "utf-8"},
    }
    bo_nap_1 = BoNapEmberCsv.tu_cau_hinh(cau_hinh_gia, khoa_duong_dan="ember_monthly")
    bo_nap_2 = BoNapEmberCsv(duong_dan=TEP_MONTHLY_MAU, encoding="utf-8")

    assert bo_nap_1 == bo_nap_2
    assert bo_nap_1.encoding == "utf-8"
    assert "BoNapEmberCsv" in repr(bo_nap_1)
    assert len(bo_nap_1.nap()) == 34


class _PhanHoiHttpGia:
    """Doi tuong phan hoi HTTP gia lap cho kiem thu offline."""

    def __init__(self, noi_dung: bytes, status: int = 200) -> None:
        self._noi_dung = noi_dung
        self.status = status

    def read(self) -> bytes:
        return self._noi_dung

    def __enter__(self) -> _PhanHoiHttpGia:
        return self

    def __exit__(self, *_: object) -> None:
        return None


def _tao_ham_urlopen_nhieu_trang(
    cac_url_da_goi: list[str],
) -> object:
    """Tao ham urlopen gia lap tra ve du lieu 2 trang tu tep mau JSON."""
    du_lieu_trang_1 = TEP_WB_TRANG_1.read_bytes()
    du_lieu_trang_2 = TEP_WB_TRANG_2.read_bytes()

    def _urlopen_gia(yeu_cau: object, timeout: int = 30) -> _PhanHoiHttpGia:
        del timeout
        url = getattr(yeu_cau, "full_url", str(yeu_cau))
        cac_url_da_goi.append(url)
        tham_so = dict(urllib_parse.parse_qsl(urllib_parse.urlsplit(url).query))
        if tham_so.get("page") == "2":
            return _PhanHoiHttpGia(du_lieu_trang_2)
        return _PhanHoiHttpGia(du_lieu_trang_1)

    return _urlopen_gia


def test_nap_du_lieu_wb_phan_trang_nhieu_trang(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Thu thap du ban ghi qua nhieu trang, bo fbclid va lam phang DataFrame."""
    cac_url_da_goi: list[str] = []
    monkeypatch.setattr(
        "co_cau_dien_gdp.nap.urllib_request.urlopen",
        _tao_ham_urlopen_nhieu_trang(cac_url_da_goi),
    )

    url_co_fbclid = (
        "https://api.worldbank.org/v2/country/all/indicator/"
        "NY.GDP.PCAP.PP.KD?format=json&fbclid=tham_so_rac"
    )
    df = nap_du_lieu(url_co_fbclid)

    assert len(cac_url_da_goi) == 2
    assert all("fbclid" not in url for url in cac_url_da_goi)
    assert len(df) == 5
    assert {"countryiso3code", "country_name", "indicator_id", "date", "value"}.issubset(
        set(df.columns)
    )
    assert {"AUT", "DEU", "VNM", "TUR"} == set(df["countryiso3code"])
    assert df["value"].isna().sum() == 1


def test_nap_du_lieu_wb_doc_bo_dem_csv_offline() -> None:
    """Doc bo dem CSV World Bank khong can mang va khong sua tep goc."""
    ma_bam_truoc = _tinh_sha256(TEP_WB_BO_DEM_MAU)
    df = nap_du_lieu(TEP_WB_BO_DEM_MAU)
    ma_bam_sau = _tinh_sha256(TEP_WB_BO_DEM_MAU)

    assert ma_bam_truoc == ma_bam_sau
    assert len(df) == 5
    assert "AUT" in set(df["countryiso3code"])


def test_nap_du_lieu_wb_doc_bo_dem_json_offline() -> None:
    """Doc truc tiep tep JSON mau khuon [metadata, records] cua World Bank."""
    df = nap_du_lieu(TEP_WB_TRANG_1)

    assert len(df) == 3
    assert list(df["countryiso3code"]) == ["AUT", "DEU", "VNM"]


def test_bo_nap_wb_tu_cau_hinh_va_luu_bo_dem(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Kiem tra tu_cau_hinh, property, tai_va_luu_bo_dem va doc lai offline."""
    cac_url_da_goi: list[str] = []
    monkeypatch.setattr(
        "co_cau_dien_gdp.nap.urllib_request.urlopen",
        _tao_ham_urlopen_nhieu_trang(cac_url_da_goi),
    )

    tep_bo_dem = tmp_path / "world_bank_gdp_ppp.csv"
    cau_hinh_gia = {
        "tham_so": {"encoding": "utf-8"},
        "world_bank_api": {
            "url_goc": (
                "https://api.worldbank.org/v2/country/all/indicator/NY.GDP.PCAP.PP.KD"
            ),
            "source": 2,
            "nam_bat_dau": 2000,
            "nam_ket_thuc": 2025,
            "per_page": 3,
            "timeout_giay": 15,
            "so_lan_thu_lai": 2,
            "duong_dan_bo_dem": str(tep_bo_dem),
        },
    }

    bo_nap = BoNapWorldBankApi.tu_cau_hinh(cau_hinh_gia)
    assert bo_nap.per_page == 3
    assert bo_nap.timeout_giay == 15
    assert "BoNapWorldBankApi" in repr(bo_nap)

    duong_dan_da_luu = bo_nap.tai_va_luu_bo_dem()
    assert duong_dan_da_luu == tep_bo_dem
    assert tep_bo_dem.exists()

    # Cam goi mang de dam bao lan nap sau doc hoan toan tu bo dem offline
    def _cam_goi_mang(*_: object, **__: object) -> None:
        raise AssertionError("Khong duoc goi mang khi bo dem da ton tai.")

    monkeypatch.setattr("co_cau_dien_gdp.nap.urllib_request.urlopen", _cam_goi_mang)
    df_offline = bo_nap.nap()
    assert len(df_offline) == 5


def test_nap_du_lieu_wb_loi_ket_noi_api(monkeypatch: pytest.MonkeyPatch) -> None:
    """Phat LoiKetNoiApi sau khi het so lan thu lai khi mat ket noi mang."""
    so_lan_goi = 0

    def _loi_mang(*_: object, **__: object) -> None:
        nonlocal so_lan_goi
        so_lan_goi += 1
        raise urllib_error.URLError("khong the ket noi")

    monkeypatch.setattr("co_cau_dien_gdp.nap.urllib_request.urlopen", _loi_mang)

    bo_nap = BoNapWorldBankApi(
        duong_dan="https://api.worldbank.org/v2/country/all/indicator/NY.GDP.PCAP.PP.KD",
        so_lan_thu_lai=2,
    )
    with pytest.raises(LoiKetNoiApi):
        bo_nap.nap()
    assert so_lan_goi == 2


def test_nap_du_lieu_wb_loi_http_va_thong_bao_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Phat LoiKetNoiApi khi gap HTTP 404 hoac thong bao loi nghiep vu tu API."""

    def _loi_404(yeu_cau: object, timeout: int = 30) -> None:
        del timeout
        raise urllib_error.HTTPError(
            url=getattr(yeu_cau, "full_url", ""),
            code=404,
            msg="Not Found",
            hdrs=None,
            fp=None,
        )

    monkeypatch.setattr("co_cau_dien_gdp.nap.urllib_request.urlopen", _loi_404)
    with pytest.raises(LoiKetNoiApi, match="404"):
        nap_du_lieu("https://api.worldbank.org/v2/country/all/indicator/SAI_MA")

    phan_hoi_loi = json.dumps(
        [{"message": [{"id": "120", "value": "Invalid indicator"}]}]
    ).encode("utf-8")
    monkeypatch.setattr(
        "co_cau_dien_gdp.nap.urllib_request.urlopen",
        lambda *_, **__: _PhanHoiHttpGia(phan_hoi_loi),
    )
    with pytest.raises(LoiKetNoiApi, match="Invalid indicator"):
        nap_du_lieu("https://api.worldbank.org/v2/country/all/indicator/SAI_MA")


def test_nap_du_lieu_wb_phan_hoi_json_hong(monkeypatch: pytest.MonkeyPatch) -> None:
    """Phat LoiDinhDangDuLieu khi phan hoi API khong phai chuoi JSON hop le."""
    monkeypatch.setattr(
        "co_cau_dien_gdp.nap.urllib_request.urlopen",
        lambda *_, **__: _PhanHoiHttpGia(b"{khong phai json"),
    )

    with pytest.raises(LoiDinhDangDuLieu):
        nap_du_lieu("https://api.worldbank.org/v2/country/all/indicator/NY.GDP.PCAP.PP.KD")


def test_nap_du_lieu_wb_bang_rong(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Phat LoiDuLieuRong cho ca API tra 0 ban ghi lan tep bo dem chi co tieu de."""
    phan_hoi_rong = json.dumps([{"page": 1, "pages": 0, "total": 0}, []]).encode(
        "utf-8"
    )
    monkeypatch.setattr(
        "co_cau_dien_gdp.nap.urllib_request.urlopen",
        lambda *_, **__: _PhanHoiHttpGia(phan_hoi_rong),
    )
    with pytest.raises(LoiDuLieuRong):
        nap_du_lieu("https://api.worldbank.org/v2/country/all/indicator/NY.GDP.PCAP.PP.KD")

    dong_tieu_de = TEP_WB_BO_DEM_MAU.read_text(encoding="utf-8").splitlines()[0]
    tep_rong = tmp_path / "wb_rong.csv"
    tep_rong.write_text(dong_tieu_de + "\n", encoding="utf-8")
    with pytest.raises(LoiDuLieuRong):
        nap_du_lieu(tep_rong)


def test_nap_du_lieu_wb_thieu_cot_bat_buoc(tmp_path: Path) -> None:
    """Phat LoiThieuCot khi tep bo dem World Bank thieu cot bat buoc 'value'."""
    df_mau = pd.read_csv(TEP_WB_BO_DEM_MAU).drop(columns=["value"])
    tep_thieu = tmp_path / "wb_thieu_cot.csv"
    df_mau.to_csv(tep_thieu, index=False)

    with pytest.raises(LoiThieuCot, match="value"):
        nap_du_lieu(tep_thieu)


def test_nap_du_lieu_wb_cot_toan_gia_tri_thieu(tmp_path: Path) -> None:
    """Phat LoiDinhDangDuLieu khi cot 'value' toan bo la gia tri thieu (NaN)."""
    df_mau = pd.read_csv(TEP_WB_BO_DEM_MAU)
    df_mau["value"] = pd.NA
    tep_toan_thieu = tmp_path / "wb_toan_thieu.csv"
    df_mau.to_csv(tep_toan_thieu, index=False)

    with pytest.raises(LoiDinhDangDuLieu, match="value"):
        nap_du_lieu(tep_toan_thieu)


def test_nap_du_lieu_wb_tep_json_khong_ton_tai(tmp_path: Path) -> None:
    """Phat LoiTepKhongTonTai khi tep bo dem JSON khong ton tai."""
    with pytest.raises(LoiTepKhongTonTai):
        nap_du_lieu(tmp_path / "khong_ton_tai.json")

# kiem thu tich hop: tai API, luu file .json, doc lai offline bang nap_du_lieu
def test_wb_luu_json_va_doc_lai_offline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Tai API -> luu file .json -> doc lai offline bang nap_du_lieu."""
    monkeypatch.setattr(
        "co_cau_dien_gdp.nap.urllib_request.urlopen",
        _tao_ham_urlopen_nhieu_trang([]),
    )

    tep_json = tmp_path / "wb_cache.json"
    bo_nap = BoNapWorldBankApi(duong_dan=tep_json)
    df_goc = bo_nap.tai_va_chuyen_doi()
    bo_nap.luu_bo_dem(df_goc)

    df_doc_lai = nap_du_lieu(tep_json)
    assert len(df_doc_lai) == len(df_goc)
    assert set(df_doc_lai["countryiso3code"]) == set(df_goc["countryiso3code"])


def test_wb_trang_2_loi_lan_dau_nhung_thu_lai_thanh_cong(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Trang 2 rot mang lan dau, thu lai lan 2 thanh cong thi van du 5 dong."""
    trang_1 = TEP_WB_TRANG_1.read_bytes()
    trang_2 = TEP_WB_TRANG_2.read_bytes()
    da_rot_trang_2 = False

    def _urlopen_gia(yeu_cau: object, timeout: int = 30) -> _PhanHoiHttpGia:
        nonlocal da_rot_trang_2
        del timeout
        url = getattr(yeu_cau, "full_url", str(yeu_cau))
        so_trang = dict(urllib_parse.parse_qsl(urllib_parse.urlsplit(url).query)).get("page")

        if so_trang == "2" and not da_rot_trang_2:
            da_rot_trang_2 = True
            raise urllib_error.URLError("Mat mang tam thoi o trang 2")

        return _PhanHoiHttpGia(trang_2 if so_trang == "2" else trang_1)

    monkeypatch.setattr("co_cau_dien_gdp.nap.urllib_request.urlopen", _urlopen_gia)

    bo_nap = BoNapWorldBankApi(duong_dan=tmp_path / "wb.csv", so_lan_thu_lai=2)
    df = bo_nap.tai_va_chuyen_doi()
    assert len(df) == 5


def test_wb_tham_so_khoi_tao_sai(tmp_path: Path) -> None:
    """Truyen sai nam hoac per_page <= 0 phai bao LoiDinhDangDuLieu."""
    with pytest.raises(LoiDinhDangDuLieu):
        BoNapWorldBankApi(duong_dan=tmp_path / "wb.csv", nam_bat_dau=2025, nam_ket_thuc=2020)

    with pytest.raises(LoiDinhDangDuLieu):
        BoNapWorldBankApi(duong_dan=tmp_path / "wb.csv", per_page=0)