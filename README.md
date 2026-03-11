# Stock Price Analyzer

An interactive web application for analyzing stock prices with machine learning predictions and technical indicators.

## Features

- **Interactive Price Charts**: View candlestick charts with moving averages
- **Technical Indicators**: RSI, MACD, and volume analysis
- **Price Prediction**: Machine learning model to predict future stock prices
- **Responsive Design**: Works on desktop and mobile devices
- **Real-time Data**: Fetches the latest stock data using Yahoo Finance

## Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd stock-price-analyzer
   ```

2. Create a virtual environment (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. Install the required packages:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Run the application:
   ```bash
   python app.py
   ```

2. Open your web browser and navigate to:
   ```
   http://127.0.0.1:8050/
   ```

3. Enter a stock symbol (e.g., AAPL, MSFT, GOOGL) and click "Analyze" to view the stock data.

## Features in Detail

### Price Chart
- Interactive candlestick chart
- 20-day Simple Moving Average (SMA)
- Zoom and pan functionality
- Hover tooltips for detailed price information

### Technical Indicators
- Relative Strength Index (RSI)
- Moving Average Convergence Divergence (MACD)
- Volume analysis
- Overbought/oversold indicators

### Price Prediction
- Machine learning model (Random Forest) for price prediction
- Prediction for next 5 days
- Model performance metrics (RMSE)

## Built With

- [Dash](https://dash.plotly.com/) - Web application framework
- [Plotly](https://plotly.com/python/) - Interactive data visualization
- [yfinance](https://pypi.org/project/yfinance/) - Yahoo Finance market data downloader
- [scikit-learn](https://scikit-learn.org/) - Machine learning library
- [Dash Bootstrap Components](https://dash-bootstrap-components.opensource.faculty.ai/) - Responsive layout components

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Disclaimer

This application is for educational and informational purposes only. The predictions and analysis provided by this tool are not financial advice. Always do your own research and consult with a licensed financial advisor before making any investment decisions.
