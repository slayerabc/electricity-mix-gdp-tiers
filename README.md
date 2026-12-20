# Co cau dien tai tao va GDP PPP cua cac quoc gia (2000-2025)

## Cau hoi phan tich

Giai doan 2000-2025, ty trong dien tai tao trung vi chenh lech bao nhieu diem phan tram giua cac nhom quoc gia phan tang theo GDP binh quan dau nguoi (PPP, gia co dinh 2021), dong thoi co cau cac nguon phat dien chinh (thuy dien, gio, mat troi, hoa thach) bien dong ra sao theo nam va theo mua?

## Nguon du lieu

Du an su dung ba bang du lieu doc lap (du lieu dien khu vuc chau Au va GDP PPP toan cau):

1. **San luong dien theo thang:** Ember Monthly Electricity Data (<https://ember-energy.org/data/monthly-electricity-data/>). Dat tep CSV tai `data/raw/release_generation_monthly_lower.csv`.
2. **San luong dien theo nam:** Ember Yearly Electricity Data (<https://ember-energy.org/data/yearly-electricity-data/>). Dat tep CSV tai `data/raw/release_generation_yearly_lower.csv`.
3. **GDP binh quan dau nguoi PPP (gia co dinh 2021):** World Bank, chi tieu `NY.GDP.PCAP.PP.KD` (<https://data.worldbank.org/indicator/NY.GDP.PCAP.PP.KD>), REST API: <https://api.worldbank.org/v2/country/all/indicator/NY.GDP.PCAP.PP.KD?format=json&per_page=1000&source=2>. Bo dem JSON offline luu tai `data/external/world_bank_gdp_ppp.json`.

Giay phep du lieu: Creative Commons Attribution 4.0 International (CC BY 4.0) cho ca Ember va World Bank Open Data.

## Cach chay

Cac lenh duoi day chay tren Windows (PowerShell hoac Git Bash) tu thu muc goc kho ma:

```bash
git clone https://github.com/slayerabc/electricity-mix-gdp-tiers.git
cd electricity-mix-gdp-tiers
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
pytest -q
python chay.py --giai-doan tat-ca --cau-hinh cau_hinh.yaml
```

De chay tung giai doan rieng le, thay `--giai-doan` bang `nap`, `lam-sach`, `phan-tich`, hoac `bieu-do`. Khi thieu `data/external/world_bank_gdp_ppp.json`, giai doan `nap` se tu dong tai va luu bo dem tu World Bank API (can ket noi mang trong lan dau).

## Cau truc thu muc

```text
co_cau_dien_gdp/
|-- README.md
|-- PHAN_CONG.md
|-- requirements.txt
|-- cau_hinh.yaml
|-- chay.py
|-- .gitignore
|-- data/
|   |-- raw/
|   |-- external/
|   |-- interim/
|   `-- processed/
|-- src/co_cau_dien_gdp/
|   |-- __init__.py
|   |-- cau_hinh.py
|   |-- lop_co_so.py
|   |-- nap.py
|   |-- lam_sach.py
|   |-- phan_tich.py
|   `-- bieu_do.py
|-- tests/
|   |-- du_lieu_mau/
|   |-- test_nap.py
|   |-- test_lam_sach.py
|   |-- test_phan_tich.py
|   `-- test_bieu_do.py
|-- notebooks/
|   |-- 1.0-khao-sat-ban-dau.ipynb
|   |-- lam-sach.ipynb
|   |-- 3.1-phan-tich-mua.ipynb
|   |-- 3.2-phan-tich-nam.ipynb
|   |-- 3.3-phan-tich-gdp.ipynb
|   `-- kiem-tra.ipynb
|-- ket_qua/
|   |-- hinh/
|   |-- bang/
|   |-- tom_tat.json
|   `-- nhat_ky.log
`-- tai_lieu/
    |-- BAO_CAO.pdf
    |-- SLIDE.pdf
    `-- tu_dien_du_lieu.md
```

## Danh sach lop

| Ten lop | Tep chua lop | Trach nhiem |
|---|---|---|
| `CauHinhError` | `src/co_cau_dien_gdp/cau_hinh.py` | Ngoai le khi tep cau hinh YAML khong ton tai hoac sai cau truc. |
| `QuanLyCauHinh` | `src/co_cau_dien_gdp/cau_hinh.py` | Doc, kiem tra tinh hop le va cung cap tham so tu `cau_hinh.yaml`. |
| `LoiDuLieu` (va 5 lop con) | `src/co_cau_dien_gdp/lop_co_so.py` | He thong ngoai le chuan ke thua `Exception` cho moi loi du lieu va API. |
| `BoNapDuLieu` | `src/co_cau_dien_gdp/lop_co_so.py` | Lop truu tuong dinh nghia giao dien chung cho cac bo nap du lieu. |
| `BoLamSachCoSo` | `src/co_cau_dien_gdp/lop_co_so.py` | Lop truu tuong quan ly cau hinh, thong ke va luu tep cho bo lam sach. |
| `BangDuLieu` | `src/co_cau_dien_gdp/lop_co_so.py` | Lop boc `DataFrame` cung cap cac thuoc tinh kiem tra kich thuoc co ban. |
| `BoNapEmberCsv` | `src/co_cau_dien_gdp/nap.py` | Nap va kiem tra dinh dang, cot bat buoc tu tep CSV Ember Monthly/Yearly. |
| `BoNapWorldBankApi` | `src/co_cau_dien_gdp/nap.py` | Goi REST API World Bank co phan trang, thu lai va doc/ghi bo dem offline. |
| `BoLamSachEmberNam` | `src/co_cau_dien_gdp/lam_sach.py` | Lam sach, chuan hoa nguon va doi chieu nhat quan du lieu Ember Yearly. |
| `BoLamSachEmberThang` | `src/co_cau_dien_gdp/lam_sach.py` | Lam sach, gan mua va chuan hoa du lieu Ember Monthly (`2010-2025`). |
| `BoLamSachWorldBank` | `src/co_cau_dien_gdp/lam_sach.py` | Lam sach chi so GDP PPP va phan tang quartile `Q1-Q4` rieng tung nam. |
| `TongHopDienGdp` | `src/co_cau_dien_gdp/phan_tich.py` | Tong hop theo nam/mua, tinh ty trong noi dia, ghep GDP va doi chieu. |
| `PhanTichNhomGdp` | `src/co_cau_dien_gdp/phan_tich.py` | Tinh trung vi ty trong tai tao va chenh lech giua cac nhom GDP `Q1-Q4`. |
| `PhanTichXuHuongNam` | `src/co_cau_dien_gdp/phan_tich.py` | Phan tich xu huong co cau 4 nguon chinh va so sanh quoc gia (`2000-2025`). |
| `PhanTichTheoMua` | `src/co_cau_dien_gdp/phan_tich.py` | Phan tich co cau va xu huong ty trong dien tai tao theo bon mua (`2010-2025`). |
| `VeBieuDoGdp` | `src/co_cau_dien_gdp/bieu_do.py` | Xuat 3 bieu do PNG so sanh ty trong tai tao va co cau nguon theo GDP. |
| `VeBieuDoNam` | `src/co_cau_dien_gdp/bieu_do.py` | Xuat 3 bieu do PNG xu huong theo nam va so sanh quoc gia tieu bieu. |
| `BieuDoPhanTichMua` | `src/co_cau_dien_gdp/bieu_do.py` | Xuat 2 bieu do PNG so sanh co cau nguon va xu huong dien tai tao theo mua. |

## Quyet dinh lam sach du lieu

| Khuyet tat | Cach xu ly | Ly do |
|---|---|---|
| Gia tri thieu | Loai `2.882` dong `Region` (Ember Monthly) va `572` dong (Ember Yearly); loai dong thieu `countryiso3code`/`value` trong World Bank; giu `NaN` cho `8` dong Kosovo (`2000-2007`) khi ghép trái. | Tranh lam meo phan vi quartile va tranh dien gia tri GDP gia tao. |
| Ban ghi trung | Loai dong trung theo khoa `(iso3, date/year, source)`; loai `44.840` dong nguon tong hop (Monthly) va `9.397` dong (Yearly), giu ngoai le `Hard coal`. | Tranh cong trung 2 lan giua nguon cha (`Fossil`, `Coal`, `Wind`) va nguon con. |
| Kieu du lieu sai | Ep kieu so nguyen cho `year`/`month`, so thuc cho `generation_twh`/`value`, chuan hoa ngay `YYYY-MM-DD`; giu `net_imports` am va loai san luong phat am bat thuong. | Dam bao phep tinh tong, ty trong va ghep khoa chinh xac. |
| Danh muc chua chuan hoa | Cat khoang trang, viet hoa ma `iso3` 3 ky tu ASCII, chuan hoa ten nguon ve 10 ten chuan theo `cau_hinh.yaml` (`39.241` dong Monthly, `10.462` dong Yearly). | Thong nhat ten nguon giua Ember Monthly va Yearly truoc khi tinh ty trong. |

## Ket qua chinh

Cac so lieu tong hop day du duoc sinh tu dong khi chay `python chay.py --giai-doan tat-ca` va ghi vao `ket_qua/tom_tat.json` (giai doan `2000-2025` cho Ember Yearly & GDP; `2010-2025` cho Ember Monthly):

- **Xu huong theo nam (toan khu vuc chau Au, 2000-2025):** Ty trong dien tai tao tang tu `18,42%` (nam 2000) len dinh `50,27%` (2024) va dat `49,86%` (2025, `+31,44` diem %); hoa thach giam tu `52,09%` xuong `31,20%` (`-20,89` diem %). Dien gio tang tu `0,63%` len `16,62%`, mat troi tang tu `0,00%` len `11,62%`, thuy dien dao dong `14,0%-17,7%`.
- **Phan tang theo nhom GDP (`Q1-Q4`, 2000-2025):** Tap 37 quoc gia chau Au phan bo vao `Q2`, `Q3`, `Q4` (khong co quan sat o `Q1_thap`); chenh lech trung vi `Q4_cao - Q2_trung_binh_thap` dat dinh `+41,95` diem % nam 2024 va `+41,07` diem % nam 2025.

## Moi truong

- Python: `3.11.9`.
- He dieu hanh: Windows 10/11 (PowerShell / Git Bash).
- Thu vien phu thuoc: ghim phien ban chinh xac trong `requirements.txt`.
