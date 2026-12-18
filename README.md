# Co cau dien tai tao va GDP PPP cua cac quoc gia (2000-2025)

## Cau hoi phan tich

Giai doan 2000-2025, ty trong dien tai tao trung vi chenh lech bao nhieu diem phan tram giua cac nhom quoc gia phan tang theo GDP binh quan dau nguoi (PPP, gia co dinh 2021), dong thoi co cau cac nguon phat dien chinh (thuy dien, gio, mat troi, hoa thach) bien dong ra sao theo nam va theo mua?

## Nguon du lieu

Du an su dung ba bang du lieu doc lap:

1. **San luong dien theo thang:** Ember Electricity Data Explorer (<https://ember-energy.org/data/electricity-data-explorer/>). Dat tep CSV tai ve tai `data/raw/release_generation_monthly_lower.csv`.
2. **San luong dien theo nam:** Ember Electricity Data Explorer (<https://ember-energy.org/data/electricity-data-explorer/>). Dat tep CSV tai ve tai `data/raw/release_generation_yearly_lower.csv`.
3. **GDP binh quan dau nguoi PPP (gia co dinh 2021):** World Bank, chi tieu `NY.GDP.PCAP.PP.KD` (<https://data.worldbank.org/indicator/NY.GDP.PCAP.PP.KD>), API: <https://api.worldbank.org/v2/country/all/indicator/NY.GDP.PCAP.PP.KD?format=json&per_page=20000>. Dat tep CSV tai `data/raw/API_NY.GDP.PCAP.PP.KD_DS2_en_csv_v2_66103.csv`.

GIAY PHEP: https://files.ember-energy.org/public-downloads/ember_electricity_data_methodology.pdf


## Cach chay

### Setup

1. Clone the repository
```bash
git clone https://github.com/slayerabc/electricity-mix-gdp-tiers.git
cd electricity-mix-gdp-tiers
```

2. Create and activate a virtual environment
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (PowerShell/CMD)
# source .venv/bin/activate     # Linux / macOS
```

3. Install the remaining dependencies
```bash
python -m pip install -r requirements.txt
```

4. Download datasets
- Access [Google Drive](https://drive.google.com/drive/folders/11MvazVUnTnHJgVHvyfZ4BxuC6RO64E5g?hl=vi) and download all 3 files
- Put 2 file .csv at `data/raw/`
- Put 1 file .json at `data/external/`

### Run project
```bash
python -m chay --giai-doan tat-ca --cau-hinh cau_hinh.yaml
```

### Run the tests
```bash
python -m pytest tests/ -v
```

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
|-- notebooks/1.0-khao-sat-ban-dau.ipynb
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


## Quyet dinh lam sach du lieu

| Khuyet tat | Cach xu ly du kien | Ly do |
|---|---|---|
| Gia tri thieu | Loai dong thieu khoa ghep/ngay/nguon; khong tu dien san luong hoac GDP khi chua co can cu | Tranh tao ra gia tri dien va GDP gia |
| Ban ghi trung | Loai dong trung theo khoa `iso3-date-source` | Moi quoc gia-thang-nguon chi nen co mot quan sat |
| Kieu du lieu sai | Chuyen `date`, `generation_twh`, `year`, GDP sang kieu phu hop; gia tri khong chuyen duoc thanh thieu va ghi nhan | Dam bao phep tinh dung |
| Danh muc chua chuan hoa | Chuan hoa ten nguon dien ve hydro/wind/solar/coal/gas/oil/fossil | Tranh tach mot nguon thanh nhieu nhom ten |

Cac khuyet tat va so luong thuc te phai duoc tinh tu tep dau vao, khong duoc xem cac quyet dinh tren la ket qua da xac nhan.

## Ket qua chinh

Cac con so se duoc sinh tu du lieu dau vao va ghi vao `ket_qua/tom_tat.json`. Chua co so lieu thuc te trong bo khung nay; khong dien gia tri uoc do.

## Moi truong

- Python: 3.13.5.
- He dieu hanh: Windows 10/11 (chay qua Git Bash hoac PowerShell).
- Thu vien phu thuoc: ghim phien ban chinh xac trong `requirements.txt` (sinh bang `python -m pip freeze > requirements.txt` trong `.venv`).
