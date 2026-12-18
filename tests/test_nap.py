"""Bo kiem thu rut gon cho chuc nang nap du lieu CSV Ember va World Bank API."""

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

from co_cau_dien_gdp.lop_co_so import (  # noqa: E402
    LoiDinhDangDuLieu,
    LoiDuLieuRong,
    LoiKetNoiApi,
    LoiTepKhongTonTai,
    LoiThieuCot,
)
from co_cau_dien_gdp.nap import (  # noqa: E402
    BoNapEmberCsv,
    BoNapWorldBankApi,
    nap_du_lieu,
)

THU_MUC_MAU = Path(__file__).resolve().parent / "du_lieu_mau"
TEP_MONTHLY_MAU = THU_MUC_MAU / "ember_monthly_mau.csv"
TEP_YEARLY_MAU = THU_MUC_MAU / "ember_yearly_mau.csv"
TEP_WB_TRANG_1 = THU_MUC_MAU / "wb_gdp_trang_1.json"
TEP_WB_TRANG_2 = THU_MUC_MAU / "wb_gdp_trang_2.json"
TEP_WB_BO_DEM_MAU = THU_MUC_MAU / "wb_gdp_bo_dem_mau.csv"


def _tinh_sha256(duong_dan: Path) -> str:
    """Tinh ma bam SHA-256 cua tep de kiem tra tinh nguyen ven."""
    return hashlib.sha256(duong_dan.read_bytes()).hexdigest()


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


def _tao_ham_urlopen_nhieu_trang(cac_url_da_goi: list[str]) -> object:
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


def _cam_goi_mang(*_: object, **__: object) -> None:
    raise AssertionError("Khong duoc goi mang khi bo dem da ton tai.")


def test_nap_du_lieu_csv_hop_le_va_khong_sua_tep_goc(tmp_path: Path) -> None:
    """Doc CSV monthly/yearly, ho tro UTF-8 BOM va giu nguyen tep goc."""
    ma_bam_truoc = _tinh_sha256(TEP_MONTHLY_MAU)
    df_thang = nap_du_lieu(TEP_MONTHLY_MAU)
    ma_bam_sau = _tinh_sha256(TEP_MONTHLY_MAU)
    assert ma_bam_truoc == ma_bam_sau
    assert isinstance(df_thang, pd.DataFrame)
    assert len(df_thang) == 34 and len(df_thang.columns) == 23
    assert "Date" in df_thang.columns and "Türkiye" in set(df_thang["Area"])

    df_nam = nap_du_lieu(TEP_YEARLY_MAU)
    assert len(df_nam) == 35
    assert "Year" in df_nam.columns and "Germany" in set(df_nam["Area"])

    tep_bom = tmp_path / "ember_bom.csv"
    tep_bom.write_text(TEP_MONTHLY_MAU.read_text(encoding="utf-8"), encoding="utf-8-sig")
    df_bom = nap_du_lieu(tep_bom)
    assert df_bom.columns[0] == "Area" and len(df_bom) == 34


def test_nap_du_lieu_csv_duong_dan_va_dinh_dang_sai(tmp_path: Path) -> None:
    """Phat dung ngoai le khi sai duong dan, thu muc, duoi tep hoac encoding."""
    with pytest.raises(LoiTepKhongTonTai):
        nap_du_lieu(tmp_path / "khong_ton_tai.csv")

    with pytest.raises(LoiTepKhongTonTai):
        nap_du_lieu(tmp_path)

    tep_txt = tmp_path / "du_lieu.txt"
    tep_txt.write_text("noi dung bat ky", encoding="utf-8")
    with pytest.raises(LoiDinhDangDuLieu):
        nap_du_lieu(tep_txt)

    tep_loi_ma = tmp_path / "sai_encoding.csv"
    tep_loi_ma.write_bytes(b"\xff\xfeArea,Year\nAustria,2024\n")
    with pytest.raises(LoiDinhDangDuLieu):
        nap_du_lieu(tep_loi_ma)


def test_nap_du_lieu_csv_rong(tmp_path: Path) -> None:
    """Phat LoiDuLieuRong voi tep 0 byte va tep chi co tieu de."""
    tep_rong = tmp_path / "rong.csv"
    tep_rong.write_bytes(b"")
    with pytest.raises(LoiDuLieuRong):
        nap_du_lieu(tep_rong)

    dong_tieu_de = TEP_MONTHLY_MAU.read_text(encoding="utf-8").splitlines()[0]
    tep_chi_tieu_de = tmp_path / "chi_tieu_de.csv"
    tep_chi_tieu_de.write_text(dong_tieu_de + "\n", encoding="utf-8")
    with pytest.raises(LoiDuLieuRong):
        nap_du_lieu(tep_chi_tieu_de)


def test_nap_du_lieu_csv_thieu_cot_va_sai_ngay(tmp_path: Path) -> None:
    """Phat LoiThieuCot khi thieu cot bat buoc/thoi gian va LoiDinhDangDuLieu khi sai ngay."""
    df_mau = pd.read_csv(TEP_MONTHLY_MAU)

    tep_thieu_cot = tmp_path / "thieu_cot.csv"
    df_mau.drop(columns=["Generation (TWh)"]).to_csv(tep_thieu_cot, index=False)
    with pytest.raises(LoiThieuCot, match="Generation \\(TWh\\)"):
        nap_du_lieu(tep_thieu_cot)

    tep_thieu_thoi_gian = tmp_path / "thieu_thoi_gian.csv"
    df_mau.drop(columns=["Date"]).to_csv(tep_thieu_thoi_gian, index=False)
    with pytest.raises(LoiThieuCot):
        nap_du_lieu(tep_thieu_thoi_gian)

    df_sai = df_mau.head(3).copy()
    df_sai["Date"] = "khong_phai_ngay"
    tep_sai_ngay = tmp_path / "sai_ngay.csv"
    df_sai.to_csv(tep_sai_ngay, index=False)
    with pytest.raises(LoiDinhDangDuLieu, match="Date"):
        nap_du_lieu(tep_sai_ngay)


def test_bo_nap_tu_cau_hinh_chuan(tmp_path: Path) -> None:
    """Khoi tao BoNapEmberCsv (monthly/yearly) va BoNapWorldBankApi tu cau_hinh chuan."""
    cau_hinh_ember = {
        "duong_dan": {"raw": str(THU_MUC_MAU)},
        "tep_du_lieu": {
            "san_luong_dien_theo_thang": "ember_monthly_mau.csv",
            "san_luong_dien_theo_nam": "ember_yearly_mau.csv",
        },
        "cot": {
            "ember_thang_goc": [
                "Area", "ISO 3 code", "Date", "Area type",
                "Electricity source", "Is aggregated source", "Generation (TWh)",
            ],
            "ember_nam_goc": [
                "Area", "ISO 3 code", "Year", "Area type",
                "Electricity source", "Is aggregated source", "Generation (TWh)",
            ],
        },
    }
    bo_thang = BoNapEmberCsv.tu_cau_hinh(
        cau_hinh_ember, khoa_duong_dan="san_luong_dien_theo_thang"
    )
    assert bo_thang.duong_dan == TEP_MONTHLY_MAU and "Date" in bo_thang.cot_bat_buoc
    assert len(bo_thang.nap()) == 34

    bo_nam = BoNapEmberCsv.tu_cau_hinh(
        cau_hinh_ember, khoa_duong_dan="san_luong_dien_theo_nam"
    )
    assert bo_nam.duong_dan == TEP_YEARLY_MAU and "Year" in bo_nam.cot_bat_buoc
    assert len(bo_nam.nap()) == 35

    tep_bo_dem = tmp_path / "wb_cache.csv"
    bo_wb = BoNapWorldBankApi.tu_cau_hinh(
        {
            "tham_so": {"encoding": "utf-8"},
            "world_bank_api": {
                "url_goc": "https://api.worldbank.org/v2/country/all/indicator/NY.GDP.PCAP.PP.KD",
                "source": 2,
                "nam_bat_dau": 2000,
                "nam_ket_thuc": 2025,
                "per_page": 3,
                "timeout_giay": 15,
                "so_lan_thu_lai": 2,
                "duong_dan_bo_dem": str(tep_bo_dem),
            },
        }
    )
    assert bo_wb.per_page == 3 and bo_wb.timeout_giay == 15
    assert bo_wb.duong_dan == tep_bo_dem


def test_nap_du_lieu_wb_phan_trang_va_lam_phang(monkeypatch: pytest.MonkeyPatch) -> None:
    """Thu thap du ban ghi qua nhieu trang, bo fbclid va lam phang DataFrame."""
    cac_url_da_goi: list[str] = []
    monkeypatch.setattr(
        "co_cau_dien_gdp.nap.urllib_request.urlopen",
        _tao_ham_urlopen_nhieu_trang(cac_url_da_goi),
    )

    url = (
        "https://api.worldbank.org/v2/country/all/indicator/"
        "NY.GDP.PCAP.PP.KD?format=json&fbclid=tham_so_rac"
    )
    df = nap_du_lieu(url)

    assert len(cac_url_da_goi) == 2
    assert all("fbclid" not in u for u in cac_url_da_goi)
    assert len(df) == 5
    assert {"countryiso3code", "country_name", "indicator_id", "date", "value"}.issubset(
        set(df.columns)
    )
    assert {"AUT", "DEU", "VNM", "TUR"} == set(df["countryiso3code"])
    assert df["value"].isna().sum() == 1


def test_nap_du_lieu_wb_doc_bo_dem_csv_va_json_offline() -> None:
    """Doc bo dem CSV va JSON World Bank offline, khong sua doi tep goc."""
    ma_bam_truoc = _tinh_sha256(TEP_WB_BO_DEM_MAU)
    df_csv = nap_du_lieu(TEP_WB_BO_DEM_MAU)
    assert _tinh_sha256(TEP_WB_BO_DEM_MAU) == ma_bam_truoc
    assert len(df_csv) == 5 and "AUT" in set(df_csv["countryiso3code"])

    df_json = nap_du_lieu(TEP_WB_TRANG_1)
    assert len(df_json) == 3
    assert list(df_json["countryiso3code"]) == ["AUT", "DEU", "VNM"]


def test_nap_du_lieu_wb_luu_va_doc_lai_offline(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Tai API -> luu bo dem CSV/JSON -> cam goi mang van doc lai du ban ghi."""
    monkeypatch.setattr(
        "co_cau_dien_gdp.nap.urllib_request.urlopen",
        _tao_ham_urlopen_nhieu_trang([]),
    )

    tep_csv = tmp_path / "world_bank_gdp_ppp.csv"
    bo_csv = BoNapWorldBankApi(duong_dan=tep_csv, per_page=3, timeout_giay=15, so_lan_thu_lai=2)
    assert bo_csv.tai_va_luu_bo_dem() == tep_csv and tep_csv.exists()

    tep_json = tmp_path / "wb_cache.json"
    bo_json = BoNapWorldBankApi(duong_dan=tep_json)
    df_goc = bo_json.tai_va_chuyen_doi()
    bo_json.luu_bo_dem(df_goc)

    monkeypatch.setattr("co_cau_dien_gdp.nap.urllib_request.urlopen", _cam_goi_mang)
    assert len(bo_csv.nap()) == 5
    df_doc_json = nap_du_lieu(tep_json)
    assert len(df_doc_json) == len(df_goc)
    assert set(df_doc_json["countryiso3code"]) == set(df_goc["countryiso3code"])


def test_wb_trang_2_loi_lan_dau_nhung_thu_lai_thanh_cong(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Trang 2 rot mang lan dau, thu lai lan 2 thanh cong van du 5 dong."""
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
    assert len(bo_nap.tai_va_chuyen_doi()) == 5


def test_nap_du_lieu_wb_loi_mang_http_va_json_hong(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Phat LoiKetNoiApi khi het retry, HTTP 404, loi API va LoiDinhDangDuLieu khi JSON hong."""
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

    monkeypatch.setattr(
        "co_cau_dien_gdp.nap.urllib_request.urlopen",
        lambda *_, **__: _PhanHoiHttpGia(b"{khong phai json"),
    )
    with pytest.raises(LoiDinhDangDuLieu):
        nap_du_lieu("https://api.worldbank.org/v2/country/all/indicator/NY.GDP.PCAP.PP.KD")


def test_nap_du_lieu_wb_ca_bien_rong_thieu_cot_toan_nan(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Ca bien WB: API/CSV rong, thieu cot value, cot value toan NaN va JSON khong ton tai."""
    phan_hoi_rong = json.dumps([{"page": 1, "pages": 0, "total": 0}, []]).encode("utf-8")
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

    df_mau = pd.read_csv(TEP_WB_BO_DEM_MAU)
    tep_thieu = tmp_path / "wb_thieu_cot.csv"
    df_mau.drop(columns=["value"]).to_csv(tep_thieu, index=False)
    with pytest.raises(LoiThieuCot, match="value"):
        nap_du_lieu(tep_thieu)

    df_na = df_mau.copy()
    df_na["value"] = pd.NA
    tep_toan_thieu = tmp_path / "wb_toan_thieu.csv"
    df_na.to_csv(tep_toan_thieu, index=False)
    with pytest.raises(LoiDinhDangDuLieu, match="value"):
        nap_du_lieu(tep_toan_thieu)

    with pytest.raises(LoiTepKhongTonTai):
        nap_du_lieu(tmp_path / "khong_ton_tai.json")


def test_wb_tham_so_khoi_tao_sai(tmp_path: Path) -> None:
    """Truyen sai khoang nam hoac per_page <= 0 phai phat LoiDinhDangDuLieu."""
    with pytest.raises(LoiDinhDangDuLieu):
        BoNapWorldBankApi(duong_dan=tmp_path / "wb.csv", nam_bat_dau=2025, nam_ket_thuc=2020)

    with pytest.raises(LoiDinhDangDuLieu):
        BoNapWorldBankApi(duong_dan=tmp_path / "wb.csv", per_page=0)