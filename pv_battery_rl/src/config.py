
from dataclasses import dataclass
from datetime import date

LAT, LON = 13.74, 100.53
TZ = "Asia/Bangkok"
WEATHER_START, WEATHER_END = "2017-01-01", "2019-12-31"   
PV_KWP = 100.0

# Gia ban le dien cho kinh doanh, cap dien ap >= 22 kV, chua gom VAT.
# Ap dung theo ngay thay vi mot hang so: QD 4495 den 19/03/2019, QD 648 tu 20/03/2019.
TARIFF_REGIMES = [
    (date(2017, 12, 1), dict(normal=2254.0, offpeak=1256.0, peak=3923.0)),  # QD 4495/QD-BCT
    (date(2019, 3, 20), dict(normal=2442.0, offpeak=1361.0, peak=4251.0)),  # QD 648/QD-BCT
]
TARIFF = TARIFF_REGIMES[0][1]   # giu tuong thich nguoc cho goi cu
TARIFF_VERIFIED = True
SELL_PRICE = 0.0

@dataclass
class Battery:
    E: float = 300.0         
    P: float = 100.0          
    eta_c: float = 0.95
    eta_d: float = 0.95
    smin_frac: float = 0.10
    smax_frac: float = 0.90
    kappa: float = 500.0      
    dt: float = 1.0           
    @property
    def smin(self): return self.smin_frac * self.E
    @property
    def smax(self): return self.smax_frac * self.E

    @property
    def s0(self): return 0.5 * self.E
