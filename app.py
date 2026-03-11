import dash
from dash import dcc, html, Input, Output, State, callback
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from datetime import datetime, timedelta
import os
from dotenv import load_dotenv

# Initialize the Dash app
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
server = app.server  # For deployment

def fetch_stock_history(raw_symbol: str, period: str, interval: str):
    """Try fetching history for common ticker variants with multiple fallbacks.
    Strategy order per candidate symbol:
      1) Ticker.history(period, interval)
      2) yf.download(symbol, period=..., interval=...)
      3) Retry with interval '1d'
      4) Retry with longer periods: 3mo, 6mo, 1y (with '1d')
    Returns (df, used_symbol)."""
    symbol = (raw_symbol or "").strip().upper()
    candidates = [symbol] if symbol else []
    if symbol and "." not in symbol:
        # Try common India exchange suffixes used by Yahoo Finance
        candidates += [f"{symbol}.NS", f"{symbol}.BO"]

    # Helper to try multiple mechanisms
    def try_fetch(s: str, per: str, inter: str, errors: list):
        # 1) Ticker.history
        try:
            df1 = yf.Ticker(s).history(
                period=per,
                interval=inter,
                repair=True,
                raise_errors=True,
            )
            if isinstance(df1, pd.DataFrame) and not df1.empty:
                return df1
            else:
                errors.append(f"Ticker.history returned empty for {s} ({per}/{inter})")
        except Exception as ex:
            errors.append(f"Ticker.history failed for {s} ({per}/{inter}): {ex!r}")
        # 2) yf.download (disable threads, set timeout)
        try:
            df2 = yf.download(
                s,
                period=per,
                interval=inter,
                auto_adjust=True,
                progress=False,
                threads=False,
                timeout=30,
                group_by=None,
                repair=True,
                raise_errors=True,
            )
            if isinstance(df2, pd.DataFrame) and not df2.empty:
                return df2
            else:
                errors.append(f"yf.download returned empty for {s} ({per}/{inter})")
        except Exception as ex:
            errors.append(f"yf.download failed for {s} ({per}/{inter}): {ex!r}")
        return pd.DataFrame()

    # Collect attempt errors for diagnostics
    attempt_errors = []

    # Try requested interval first
    for s in candidates:
        df = try_fetch(s, period, interval, attempt_errors)
        if not df.empty:
            return df, s

    # Fallback to daily interval
    for s in candidates:
        df = try_fetch(s, period, '1d', attempt_errors)
        if not df.empty:
            return df, s

    # Fallback to longer periods with daily interval
    longer_periods = []
    if period in ('1mo', '3mo'):
        longer_periods = ['3mo', '6mo', '1y'] if period == '1mo' else ['6mo', '1y']
    elif period == '6mo':
        longer_periods = ['1y']
    for s in candidates:
        for per in longer_periods:
            df = try_fetch(s, per, '1d', attempt_errors)
            if not df.empty:
                return df, s

    tried = ", ".join(candidates) if candidates else symbol or "<empty>"
    diag = "\n- ".join(attempt_errors) if attempt_errors else "No exceptions captured"
    raise RuntimeError(
        (
            f"No data fetched for symbol '{raw_symbol}' (normalized candidates: [{tried}]).\n"
            f"Tried period/interval fallbacks. Detailed attempts:\n- {diag}\n"
            "Tips: If this is an Indian stock, include suffix like .NS or .BO; check network/VPN/proxy; "
            "upgrade yfinance; try a different period/interval."
        )
    )

# App layout
app.layout = dbc.Container([
    dbc.Row([
        dbc.Col(html.H1("📈 Stock Price Analyzer", className="text-center my-4"), width=12)
    ]),
    
    dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardHeader("Stock Selection"),
                dbc.CardBody([
                    dbc.Label("Enter Stock Ticker (e.g., AAPL, MSFT, GOOGL):"),
                    dbc.Input(id='stock-input', type='text', value='AAPL'),
                    html.Br(),
                    
                    dbc.Label("Select Time Period:"),
                    dcc.Dropdown(
                        id='period-dropdown',
                        options=[
                            {'label': '1 Month', 'value': '1mo'},
                            {'label': '3 Months', 'value': '3mo'},
                            {'label': '6 Months', 'value': '6mo'},
                            {'label': '1 Year', 'value': '1y'},
                            {'label': '5 Years', 'value': '5y'},
                            {'label': 'Max', 'value': 'max'}
                        ],
                        value='1y',
                        clearable=False
                    ),
                    html.Br(),
                    
                    dbc.Label("Select Interval:"),
                    dcc.Dropdown(
                        id='interval-dropdown',
                        options=[
                            {'label': '1 Day', 'value': '1d'},
                            {'label': '1 Week', 'value': '1wk'},
                            {'label': '1 Month', 'value': '1mo'}
                        ],
                        value='1d',
                        clearable=False
                    ),
                    html.Br(),
                    
                    dbc.Button('Analyze', id='analyze-button', color='primary', className='w-100')
                ])
            ]),
            
            dcc.Loading(
                id='loading-info',
                type='dot',
                children=html.Div(id='stock-info', className='mt-4')
            )
        ], md=4),
        
        dbc.Col([
            dbc.Tabs([
                dbc.Tab(label="Price Chart", tab_id="price-tab"),
                dbc.Tab(label="Technical Indicators", tab_id="indicators-tab"),
                dbc.Tab(label="Price Prediction", tab_id="prediction-tab"),
            ], id="tabs", active_tab="price-tab"),
            
            dcc.Loading(
                id='loading-tabs',
                type='cube',
                children=html.Div(id="tab-content", className="p-4")
            )
        ], md=8)
    ]),
    
    dcc.Store(id='stock-data')
], fluid=True)

# Callback to update stock data
@app.callback(
    [Output('stock-data', 'data'),
     Output('stock-info', 'children')],
    [Input('analyze-button', 'n_clicks')],
    [State('stock-input', 'value'),
     State('period-dropdown', 'value'),
     State('interval-dropdown', 'value')]
)
def update_stock_data(n_clicks, symbol, period, interval):
    if n_clicks is None:
        return None, ""
        
    try:
        # Fetch data with fallbacks
        df, used_symbol = fetch_stock_history(symbol, period, interval)
        if df.empty:
            return None, dbc.Alert(
                "No data found for the given symbol. Tip: try exchange suffixes like .NS or .BO (e.g., RELIANCE.NS).",
                color="danger"
            )

        # Get company info safely
        company_name = used_symbol
        current_price = 'N/A'
        change = 'N/A'
        change_percent = 'N/A'
        try:
            info = yf.Ticker(used_symbol).info
            company_name = info.get('longName', used_symbol)
            current_price = info.get('currentPrice', info.get('regularMarketPrice', 'N/A'))
            change = info.get('regularMarketChange', 'N/A')
            change_percent = info.get('regularMarketChangePercent', 'N/A')
        except Exception:
            pass
        
        # Create info card
        info_card = dbc.Card([
            dbc.CardHeader(html.H4(company_name, className="mb-0")),
            dbc.CardBody([
                html.H5(
                    f"${current_price:,.2f}" if isinstance(current_price, (int, float)) else str(current_price),
                    className="card-title"
                ),
                html.P([
                    f"{change:+.2f} " if isinstance(change, (int, float)) else "",
                    f"({change_percent:+.2f}%)" if isinstance(change_percent, (int, float)) else "",
                    html.Span(" today", className="text-muted")
                ], className=f"card-text {'text-success' if isinstance(change, (int, float)) and change >= 0 else 'text-danger'}")
            ])
        ])
        
        return df.to_json(date_format='iso', orient='split'), info_card
        
    except Exception as e:
        return None, dbc.Alert(f"Error: {str(e)}", color="danger")

# Callback to update tab content
@app.callback(
    Output('tab-content', 'children'),
    [Input('tabs', 'active_tab'),
     Input('stock-data', 'data')],
    prevent_initial_call=True
)
def render_tab_content(active_tab, stock_data):
    if stock_data is None:
        return dbc.Alert("Please select a stock and click 'Analyze'.", color="info")
    
    df = pd.read_json(stock_data, orient='split')
    
    if active_tab == 'price-tab':
        return render_price_chart(df)
    elif active_tab == 'indicators-tab':
        return render_indicators(df)
    elif active_tab == 'prediction-tab':
        return render_prediction(df)
    
    return ""

def render_price_chart(df):
    fig = go.Figure()
    
    # Add candlestick chart
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df['Open'],
        high=df['High'],
        low=df['Low'],
        close=df['Close'],
        name='Price',
        increasing_line_color='#2ecc71',
        decreasing_line_color='#e74c3c'
    ))
    
    # Add 20-day moving average
    df['SMA20'] = df['Close'].rolling(window=20).mean()
    fig.add_trace(go.Scatter(
        x=df.index,
        y=df['SMA20'],
        name='20-Day SMA',
        line=dict(color='#3498db', width=2)
    ))
    
    # Update layout
    fig.update_layout(
        title='Stock Price with Moving Average',
        xaxis_title='Date',
        yaxis_title='Price ($)',
        template='plotly_white',
        showlegend=True,
        height=600,
        xaxis=dict(
            rangeselector=dict(
                buttons=list([
                    dict(count=1, label='1m', step='month', stepmode='backward'),
                    dict(count=3, label='3m', step='month', stepmode='backward'),
                    dict(count=6, label='6m', step='month', stepmode='backward'),
                    dict(count=1, label='1y', step='year', stepmode='backward'),
                    dict(step='all')
                ])
            ),
            rangeslider=dict(visible=True),
            type='date'
        )
    )
    
    return dcc.Graph(figure=fig)

def render_indicators(df):
    # Calculate RSI
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    df['RSI'] = 100 - (100 / (1 + rs))
    
    # Calculate MACD
    exp1 = df['Close'].ewm(span=12, adjust=False).mean()
    exp2 = df['Close'].ewm(span=26, adjust=False).mean()
    df['MACD'] = exp1 - exp2
    df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()
    
    # Ensure Volume exists; some intervals/markets omit it
    vol_series = df['Volume'] if 'Volume' in df.columns else pd.Series(0, index=df.index)
    vol_series = vol_series.fillna(0)
    
    # Create subplots
    from plotly.subplots import make_subplots
    
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, 
                       vertical_spacing=0.05,
                       row_heights=[0.5, 0.2, 0.15, 0.15])
    
    # Price chart
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df['Open'],
        high=df['High'],
        low=df['Low'],
        close=df['Close'],
        name='Price',
        increasing_line_color='#2ecc71',
        decreasing_line_color='#e74c3c'
    ), row=1, col=1)
    
    # Volume
    fig.add_trace(go.Bar(
        x=df.index,
        y=vol_series,
        name='Volume',
        marker_color='#3498db',
        opacity=0.5
    ), row=2, col=1)
    
    # RSI
    fig.add_trace(go.Scatter(
        x=df.index,
        y=df['RSI'],
        name='RSI',
        line=dict(color='#9b59b6', width=2)
    ), row=3, col=1)

    # MACD and Signal
    fig.add_trace(go.Scatter(
        x=df.index,
        y=df['MACD'],
        name='MACD',
        line=dict(color='#e67e22', width=1.8)
    ), row=4, col=1)
    fig.add_trace(go.Scatter(
        x=df.index,
        y=df['Signal_Line'],
        name='Signal',
        line=dict(color='#16a085', width=1.5, dash='dot')
    ), row=4, col=1)
    
    # Add RSI levels
    fig.add_hline(y=70, line_dash="dash", line_color="red", row=3, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="green", row=3, col=1)
    
    # Update layout
    fig.update_layout(
        title='Technical Indicators',
        template='plotly_white',
        showlegend=False,
        height=900,
        hovermode='x unified'
    )
    
    fig.update_xaxes(title_text="Date", row=4, col=1)
    fig.update_yaxes(title_text="Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    fig.update_yaxes(title_text="RSI", row=3, col=1)
    fig.update_yaxes(title_text="MACD", row=4, col=1)
    
    return dcc.Graph(figure=fig)

def render_prediction(df):
    # Prepare data for prediction
    df_pred = df[['Close']].copy()
    
    # Create features
    for i in range(1, 6):
        df_pred[f'lag_{i}'] = df_pred['Close'].shift(i)
    
    df_pred = df_pred.dropna()

    # Guard: need enough data points
    if len(df_pred) < 30:
        return dbc.Alert("Not enough data to run prediction. Try selecting a longer period.", color="warning")
    
    # Split data
    X = df_pred.drop('Close', axis=1)
    y = df_pred['Close']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
    
    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    mse = mean_squared_error(y_test, y_pred)
    rmse = mse ** 0.5
    
    # Create prediction for next 5 days
    last_features = X.iloc[-1:].values
    future_predictions = []
    future_dates = []
    
    for i in range(5):
        next_pred = model.predict(last_features)[0]
        future_predictions.append(next_pred)
        future_dates.append(df.index[-1] + pd.Timedelta(days=i+1))
        
        # Update features for next prediction
        last_features = np.roll(last_features, -1)
        last_features[0, -1] = next_pred
    
    # Create figure
    fig = go.Figure()
    
    # Actual data
    fig.add_trace(go.Scatter(
        x=df.index,
        y=df['Close'],
        name='Actual',
        line=dict(color='#3498db', width=2)
    ))
    
    # Test predictions
    fig.add_trace(go.Scatter(
        x=X_test.index,
        y=y_pred,
        name='Test Predictions',
        line=dict(color='#e74c3c', width=2, dash='dash')
    ))
    
    # Future predictions
    fig.add_trace(go.Scatter(
        x=future_dates,
        y=future_predictions,
        name='Future Predictions',
        line=dict(color='#2ecc71', width=2, dash='dot')
    ))
    
    # Update layout
    fig.update_layout(
        title=f'Stock Price Prediction (RMSE: {rmse:.2f})',
        xaxis_title='Date',
        yaxis_title='Price ($)',
        template='plotly_white',
        showlegend=True,
        height=600
    )
    
    # Create metrics card
    metrics_card = dbc.Card([
        dbc.CardHeader("Model Performance"),
        dbc.CardBody([
            html.P(f"Root Mean Squared Error (RMSE): {rmse:.2f}", className="card-text"),
            html.P("The model predicts the next day's closing price based on the previous 5 days.", 
                  className="text-muted small"),
            html.P("Note: Stock market predictions are inherently uncertain. Use this for informational purposes only.",
                  className="text-warning small mt-2")
        ])
    ], className="mb-4")
    
    return [
        metrics_card,
        dcc.Graph(figure=fig)
    ]

if __name__ == '__main__':
    app.run(debug=True)
