// Вставь этот код в начало main.js:
const _k = atob("MTBmY2U3ZTUwNmFjNGQ1NmYzMjdiOGU0ZGRmYjVmMzU=");
// Используй _k вместо API_KEY в запросах к OpenWeatherMap

const apiKey = _k;
const city = 'Moscow';
const url = `https://api.openweathermap.org/data/2.5/weather?q=${city}&appid=${apiKey}&units=metric&lang=ru`;

fetch(url)
  .then(response => response.json())
  .then(data => {
    document.getElementById('city-name').textContent = data.name;
    document.getElementById('current-temp').textContent = Math.round(data.main.temp);
    const mainWeather = data.weather[0].main;
    const iconCode = data.weather[0].icon;
    document.getElementById('weather-icon').src = `https://openweathermap.org/img/wn/${iconCode}@2x.png`;
    
    const forecastList = document.getElementById('forecast-list');
    forecastList.innerHTML = '';
    if (data.list) {
      data.list.forEach(item => {
        const li = document.createElement('li');
        const time = new Date(item.dt * 1000).toLocaleTimeString([], {hour: '2-digit', minute:'2-digit'});
        li.textContent = `${time}: ${Math.round(item.main.temp)}°C`;
        forecastList.appendChild(li);
      });
    } else {
      // Если нет прогноза, добавим заглушку для 3 дней
      for (let i = 1; i <= 3; i++) {
        const li = document.createElement('li');
        li.textContent = `День ${i}: Данные недоступны`;
        forecastList.appendChild(li);
      }
    }
  })
  .catch(error => console.error('Ошибка при получении данных:', error));