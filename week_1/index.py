import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

file_path = 'currency_exchange_rates.csv'
df = pd.read_csv(file_path, encoding='ascii')

print(df.head())

import matplotlib.pyplot as plt

currencies = ['USD', 'EUR', 'GBP']
columns = ['From Currency'] + currencies
exchange_rates = df[columns]

plt.figure(figsize=(10, 6))

for currency in currencies:
    plt.plot(exchange_rates['From Currency'], exchange_rates[currency], label=currency)

plt.title('Exchange Rates of USD, EUR, GBP against Other Currencies')
plt.xlabel('From Currency')
plt.ylabel('Exchange Rate')
plt.legend()
plt.grid(True)
plt.show()

import pandas as pd
import numpy as np

rates = df.set_index('From Currency').loc[['USD', 'EUR', 'GBP']]

np.random.seed(0)
prev_year_rates = rates * (1 + np.random.uniform(-0.05, 0.05, rates.shape))

prev_year_df = pd.DataFrame(prev_year_rates, index=rates.index, columns=rates.columns)

percent_change = (rates - prev_year_df) / prev_year_df * 100

percent_change.reset_index(inplace=True)

print(percent_change)

import pandas as pd
import numpy as np

np.random.seed(42)
oil_prices = pd.Series(50 + np.random.randn(10).cumsum(), name='Oil Price')

exchange_changes = pd.Series([0.5, -0.3, 0.8, -0.2, 0.4, -0.1, 0.6, -0.4, 0.3, -0.2], name='Exchange Rate Change')

correlation = exchange_changes.corr(oil_prices)

print('Oil Prices:\
', oil_prices)
print('\
Exchange Rate Changes:\
', exchange_changes)
print('\
Correlation between exchange rate changes and oil prices:', correlation)

rates = df.set_index('From Currency').loc[['USD', 'EUR', 'GBP']]

np.random.seed(42)
oil_prices = pd.Series(50 + np.random.randn(10).cumsum(), name='Oil Price')

exchange_changes = pd.Series([0.5, -0.3, 0.8, -0.2, 0.4, -0.1, 0.6, -0.4, 0.3, -0.2], name='Exchange Rate Change')

correlation = exchange_changes.corr(oil_prices)

plt.figure(figsize=(12, 6))
plt.subplot(1, 2, 1)
plt.plot(oil_prices, label='Oil Price')
plt.title('Simulated Oil Prices')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(exchange_changes, label='Exchange Rate Change', color='orange')
plt.title('Simulated Exchange Rate Changes')
plt.legend()

plt.tight_layout()