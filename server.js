'use strict';

/**
 * NEON AI 1.0 — сервер.
 *  - Express + официальная библиотека OpenAI (Responses API, потоковая передача)
 *  - Пароль доступа + подписанная HTTP-only cookie
 *  - Ограничение частоты запросов, CSP с nonce, проверка Origin
 *  - Ключ OPENAI_API_KEY читается только из переменной окружения на сервере
 */

require('dotenv').config({ quiet: true });

const path = require('node:path');
const fs = require('node:fs');
const crypto = require('node:crypto');
const express = require('express');
const helmet = require('helmet');
const { rateLimit } = require('express-rate-limit');

const openaiModule = require('openai');
const OpenAI = openaiModule.OpenAI || openaiModule.default || openaiModule;

// ---------------------------------------------------------------------------
// Конфигурация
// ---------------------------------------------------------------------------

const PORT = Number(process.env.PORT) || 3000;
const IS_PROD = process.env.NODE_ENV === 'production';
const OPENAI_API_KEY = (process.env.OPENAI_API_KEY || '').trim();
const ACCESS_PASSWORD = process.env.ACCESS_PASSWORD || '';
const DEFAULT_MODEL = (process.env.OPENAI_MODEL || 'gpt-4.1-mini').trim();
const SESSION_TTL_MS = (Number(process.env.SESSION_TTL_HOURS) || 168) * 60 * 60 * 1000;
const CHAT_RATE_LIMIT = Number(process.env.CHAT_RATE_LIMIT) || 20;
const LOGIN_RATE_LIMIT = Number(process.env.LOGIN_RATE_LIMIT) || 8;
const FALLBACK_MODELS = (process.env.OPENAI_MODELS || 'gpt-4.1-mini,gpt-4.1,gpt-4o-mini,gpt-4o,o4-mini')
  .split(',')
  .map((s) => s.trim())
  .filter(Boolean);

const COOKIE_NAME = IS_PROD ? '__Host-neon_session' : 'neon_session';

const LIMITS = {
  maxMessages: 40, // сколько последних сообщений уходит в модель
  maxMessageChars: 20000,
  maxFiles: 4,
  maxFileBytes: 5 * 1024 * 1024,
  maxNameChars: 40,
  maxPersonalityChars: 1500,
};

if (ACCESS_PASSWORD.length < 8) {
  console.error(
    '[NEON AI] Ошибка конфигурации: переменная ACCESS_PASSWORD не задана или короче 8 символов.\n' +
      '          Без пароля приложение не запускается, чтобы никто посторонний не расходовал ваш ключ OpenAI.'
  );
  process.exit(1);
}

if (!OPENAI_API_KEY) {
  console.warn(
    '[NEON AI] Предупреждение: OPENAI_API_KEY не задан. Интерфейс откроется, но запросы к ИИ будут возвращать ошибку конфигурации.'
  );
}

if (!process.env.SESSION_SECRET) {
  console.warn('[NEON AI] SESSION_SECRET не задан — секрет сессий выводится из ACCESS_PASSWORD. Рекомендуется задать отдельный.');
}

// Ключ подписи cookie. В него подмешан пароль: смена пароля сразу разлогинивает всех.
const SIGNING_KEY = crypto
  .createHmac('sha256', process.env.SESSION_SECRET || 'neon-ai-default-secret')
  .update(ACCESS_PASSWORD)
  .digest();

const PASSWORD_DIGEST = crypto.createHash('sha256').update(ACCESS_PASSWORD).digest();

const client = OPENAI_API_KEY
  ? new OpenAI({
      apiKey: OPENAI_API_KEY,
      baseURL: process.env.OPENAI_BASE_URL || undefined,
      maxRetries: 2,
      timeout: 5 * 60 * 1000,
    })
  : null;

// ---------------------------------------------------------------------------
// Сессии (stateless, подписанный токен в HTTP-only cookie)
// ---------------------------------------------------------------------------

function sign(value) {
  return crypto.createHmac('sha256', SIGNING_KEY).update(value).digest('base64url');
}

function createToken() {
  const payload = `${Date.now() + SESSION_TTL_MS}.${crypto.randomBytes(12).toString('base64url')}`;
  return `${payload}.${sign(payload)}`;
}

function verifyToken(token) {
  if (typeof token !== 'string') return false;
  const parts = token.split('.');
  if (parts.length !== 3) return false;
  const payload = `${parts[0]}.${parts[1]}`;
  const expected = Buffer.from(sign(payload));
  const given = Buffer.from(parts[2]);
  if (expected.length !== given.length || !crypto.timingSafeEqual(expected, given)) return false;
  const exp = Number(parts[0]);
  return Number.isFinite(exp) && exp > Date.now();
}

function parseCookies(header) {
  const out = {};
  if (!header) return out;
  for (const part of header.split(';')) {
    const idx = part.indexOf('=');
    if (idx < 0) continue;
    const key = part.slice(0, idx).trim();
    const val = part.slice(idx + 1).trim();
    if (!key) continue;
    try {
      out[key] = decodeURIComponent(val);
    } catch {
      out[key] = val;
    }
  }
  return out;
}

function isAuthenticated(req) {
  return verifyToken(parseCookies(req.headers.cookie)[COOKIE_NAME]);
}

function cookieOptions() {
  return { httpOnly: true, secure: IS_PROD, sameSite: 'strict', path: '/' };
}

function passwordMatches(candidate) {
  const digest = crypto.createHash('sha256').update(String(candidate)).digest();
  return crypto.timingSafeEqual(digest, PASSWORD_DIGEST);
}

// ---------------------------------------------------------------------------
// Приложение
// ---------------------------------------------------------------------------

const app = express();
app.disable('x-powered-by');
app.set('trust proxy', 1); // Render стоит за одним прокси — нужно для корректного IP в лимитере и secure-cookie

// nonce для CSP (inline-скрипт и стили в index.html)
app.use((req, res, next) => {
  res.locals.nonce = crypto.randomBytes(16).toString('base64');
  next();
});

app.use(
  helmet({
    contentSecurityPolicy: {
      useDefaults: false,
      directives: {
        defaultSrc: ["'self'"],
        scriptSrc: ["'self'", (req, res) => `'nonce-${res.locals.nonce}'`],
        styleSrc: ["'self'", (req, res) => `'nonce-${res.locals.nonce}'`],
        styleSrcAttr: ["'none'"],
        imgSrc: ["'self'", 'data:'],
        fontSrc: ["'self'"],
        connectSrc: ["'self'"],
        objectSrc: ["'none'"],
        baseUri: ["'self'"],
        formAction: ["'self'"],
        frameAncestors: ["'none'"],
        ...(IS_PROD ? { upgradeInsecureRequests: [] } : {}),
      },
    },
    referrerPolicy: { policy: 'no-referrer' },
    crossOriginEmbedderPolicy: false,
  })
);

app.use(express.json({ limit: '28mb' }));

// Защита от CSRF: только JSON (форсирует CORS-preflight) и совпадающий Origin.
app.use('/api', (req, res, next) => {
  if (req.method === 'POST') {
    if (!req.is('application/json')) {
      return res.status(415).json({ error: 'Ожидается Content-Type: application/json.' });
    }
    const origin = req.get('origin');
    if (origin) {
      let host = '';
      try {
        host = new URL(origin).host;
      } catch {
        /* пустой host => отказ ниже */
      }
      if (host !== req.get('host')) {
        return res.status(403).json({ error: 'Запрос с чужого источника отклонён.' });
      }
    }
  }
  res.setHeader('Cache-Control', 'no-store');
  next();
});

// Неверный JSON -> понятная ошибка
app.use((err, req, res, next) => {
  if (err && (err.type === 'entity.parse.failed' || err.type === 'entity.too.large')) {
    const tooLarge = err.type === 'entity.too.large';
    return res.status(tooLarge ? 413 : 400).json({
      error: tooLarge ? 'Слишком большой запрос.' : 'Некорректный JSON в запросе.',
    });
  }
  return next(err);
});

// ---------------------------------------------------------------------------
// Ограничение частоты запросов
// ---------------------------------------------------------------------------

function limiter(options) {
  return rateLimit({
    standardHeaders: 'draft-7',
    legacyHeaders: false,
    ...options,
    handler: (req, res) => {
      res.status(429).json({ error: options.message });
    },
  });
}

const generalLimiter = limiter({
  windowMs: 60 * 1000,
  limit: 120,
  message: 'Слишком много запросов. Подождите минуту.',
});
const loginLimiter = limiter({
  windowMs: 15 * 60 * 1000,
  limit: LOGIN_RATE_LIMIT,
  skipSuccessfulRequests: true,
  message: 'Слишком много неудачных попыток входа. Попробуйте через 15 минут.',
});
const chatLimiter = limiter({
  windowMs: 60 * 1000,
  limit: CHAT_RATE_LIMIT,
  message: `Превышен лимит: не более ${CHAT_RATE_LIMIT} запросов к ИИ в минуту. Немного подождите.`,
});

app.use('/api', generalLimiter);

// ---------------------------------------------------------------------------
// Страница
// ---------------------------------------------------------------------------

const INDEX_PATH = path.join(__dirname, 'index.html');
const INDEX_TEMPLATE = fs.readFileSync(INDEX_PATH, 'utf8');

function sendIndex(req, res) {
  res.setHeader('Cache-Control', 'no-store');
  res.type('html').send(INDEX_TEMPLATE.split('__NONCE__').join(res.locals.nonce));
}

app.get('/', sendIndex);
app.get('/index.html', sendIndex);
app.use(express.static(path.join(__dirname, 'public'), { index: false, maxAge: '1h' }));

app.get('/healthz', (req, res) => {
  res.json({ ok: true });
});

// ---------------------------------------------------------------------------
// Авторизация
// ---------------------------------------------------------------------------

function requireAuth(req, res, next) {
  if (!isAuthenticated(req)) {
    return res.status(401).json({ error: 'Требуется вход.', code: 'unauthorized' });
  }
  return next();
}

app.get('/api/session', (req, res) => {
  res.json({
    authenticated: isAuthenticated(req),
    configured: Boolean(client),
    defaultModel: DEFAULT_MODEL,
    limits: LIMITS,
  });
});

app.post('/api/login', loginLimiter, (req, res) => {
  const password = req.body && req.body.password;
  if (typeof password !== 'string' || password.length === 0 || password.length > 512) {
    return res.status(400).json({ error: 'Введите пароль.' });
  }
  if (!passwordMatches(password)) {
    return res.status(401).json({ error: 'Неверный пароль.' });
  }
  res.cookie(COOKIE_NAME, createToken(), { ...cookieOptions(), maxAge: SESSION_TTL_MS });
  return res.json({ ok: true });
});

app.post('/api/logout', (req, res) => {
  res.clearCookie(COOKIE_NAME, cookieOptions());
  res.json({ ok: true });
});

// ---------------------------------------------------------------------------
// Модели
// ---------------------------------------------------------------------------

const MODEL_ID_RE = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,79}$/;
const MODEL_INCLUDE_RE = /^(gpt-|o\d|chatgpt-)/;
const MODEL_EXCLUDE_RE = /(embed|whisper|tts|audio|realtime|transcribe|image|moderation|search|instruct|dall|davinci|babbage|computer-use)/;

let modelsCache = { at: 0, list: null };

app.get('/api/models', requireAuth, async (req, res) => {
  const unique = (arr) => [...new Set(arr)];
  if (!client) {
    return res.json({ models: unique([DEFAULT_MODEL, ...FALLBACK_MODELS]), source: 'fallback' });
  }
  if (modelsCache.list && Date.now() - modelsCache.at < 10 * 60 * 1000) {
    return res.json({ models: modelsCache.list, source: 'api' });
  }
  try {
    const ids = [];
    const page = await client.models.list();
    for await (const m of page) {
      if (MODEL_INCLUDE_RE.test(m.id) && !MODEL_EXCLUDE_RE.test(m.id)) ids.push(m.id);
    }
    const list = unique([DEFAULT_MODEL, ...ids.sort()]);
    modelsCache = { at: Date.now(), list };
    return res.json({ models: list, source: 'api' });
  } catch (err) {
    console.warn('[NEON AI] Не удалось получить список моделей:', err && err.message);
    return res.json({ models: unique([DEFAULT_MODEL, ...FALLBACK_MODELS]), source: 'fallback' });
  }
});

// ---------------------------------------------------------------------------
// Чат (потоковый ответ, Server-Sent Events поверх POST)
// ---------------------------------------------------------------------------

function cleanText(value, max) {
  return String(value || '')
    .replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/g, '')
    .trim()
    .slice(0, max);
}

function buildInstructions(name, personality, language, responseLength) {
  const assistantName = cleanText(name, LIMITS.maxNameChars) || 'NEON';
  const character = cleanText(personality, LIMITS.maxPersonalityChars);
  return [
    `Тебя зовут ${assistantName}. Ты персональный ИИ-помощник в приложении NEON AI.`,
    character ? `Твой характер и стиль общения: ${character}` : '',
    language === 'ru' ? 'Отвечай всегда на русском языке.' : language === 'en' ? 'Always answer in English.' : '',
    responseLength === 'short' ? 'Отвечай кратко, если пользователь не просит подробностей.' : responseLength === 'long' ? 'Давай подробные, хорошо структурированные ответы.' : '',
    'Когда это уместно, оформляй ответ в Markdown (списки, заголовки, блоки кода с указанием языка).',
  ]
    .filter(Boolean)
    .join('\n');
}

function validateChatBody(body) {
  if (!body || typeof body !== 'object') return { error: 'Пустой запрос.' };

  const model = typeof body.model === 'string' && body.model.trim() ? body.model.trim() : DEFAULT_MODEL;
  if (!MODEL_ID_RE.test(model)) return { error: 'Некорректное имя модели.' };

  if (!Array.isArray(body.messages) || body.messages.length === 0) {
    return { error: 'Список сообщений пуст.' };
  }

  let messages = [];
  const allowedTypes = new Set(['image/png', 'image/jpeg', 'image/webp', 'application/pdf', 'text/plain']);
  for (const m of body.messages) {
    if (!m || (m.role !== 'user' && m.role !== 'assistant')) {
      return { error: 'Некорректный формат сообщений.' };
    }
    if (typeof m.content !== 'string') return { error: 'Некорректный текст сообщения.' };
    const text = m.content.slice(0, LIMITS.maxMessageChars);
    const parts = [];
    if (text.trim()) parts.push({ type: 'input_text', text });
    if (m.attachments !== undefined) {
      if (m.role !== 'user' || !Array.isArray(m.attachments) || m.attachments.length > LIMITS.maxFiles) {
        return { error: 'Некорректный список вложений.' };
      }
      for (const file of m.attachments) {
        if (!file || typeof file.name !== 'string' || typeof file.mime !== 'string' || typeof file.data !== 'string' || !allowedTypes.has(file.mime)) {
          return { error: 'Формат вложения не поддерживается.' };
        }
        const match = file.data.match(/^data:([\w.+-]+\/[\w.+-]+);base64,([A-Za-z0-9+/=]+)$/);
        if (!match || match[1] !== file.mime) return { error: 'Некорректные данные файла.' };
        const bytes = Buffer.from(match[2], 'base64');
        if (!bytes.length || bytes.length > LIMITS.maxFileBytes) return { error: 'Каждый файл должен быть не больше 5 МБ.' };
        const name = cleanText(file.name, 120) || 'attachment';
        if (file.mime.startsWith('image/')) {
          parts.push({ type: 'input_image', image_url: `data:${file.mime};base64,${bytes.toString('base64')}` });
        } else if (file.mime === 'application/pdf') {
          parts.push({ type: 'input_file', filename: name, file_data: `data:application/pdf;base64,${bytes.toString('base64')}` });
        } else {
          const decoded = bytes.toString('utf8');
          parts.push({ type: 'input_text', text: `\n\n[Файл ${name}]\n${decoded.slice(0, 100000)}` });
        }
      }
    }
    if (parts.length) messages.push({ role: m.role, content: (m.role === 'assistant' || !m.attachments || !m.attachments.length) ? text : parts });
  }
  messages = messages.slice(-LIMITS.maxMessages);
  while (messages.length && messages[0].role !== 'user') messages.shift();
  if (!messages.length || messages[messages.length - 1].role !== 'user') {
    return { error: 'Последнее сообщение должно быть от пользователя.' };
  }

  return {
    model,
    input: messages,
    instructions: buildInstructions(body.assistantName, body.personality, body.language, body.responseLength),
  };
}

function describeApiError(err) {
  const status = err && typeof err.status === 'number' ? err.status : 0;
  const apiMessage = (err && (err.error && err.error.message ? err.error.message : err.message)) || '';
  const code = err && (err.code || (err.error && err.error.code));

  if (status === 401) {
    return { status: 502, message: 'OpenAI отклонил ключ API. Проверьте OPENAI_API_KEY на сервере.' };
  }
  if (status === 403) {
    return { status: 502, message: 'Доступ к этой модели или региону запрещён для вашего ключа OpenAI.' };
  }
  if (status === 404) {
    return { status: 400, message: 'Модель не найдена или недоступна для вашего ключа. Выберите другую в настройках.' };
  }
  if (status === 429) {
    if (code === 'insufficient_quota') {
      return { status: 502, message: 'На аккаунте OpenAI закончились средства или квота. Проверьте биллинг.' };
    }
    return { status: 429, message: 'OpenAI ограничил частоту запросов. Подождите немного и повторите.' };
  }
  if (status === 400 || status === 422) {
    return { status: 400, message: `OpenAI не принял запрос: ${apiMessage || 'некорректные параметры.'}` };
  }
  if (status >= 500) {
    return { status: 502, message: 'Сервис OpenAI временно недоступен. Повторите попытку позже.' };
  }
  if (err && (err.name === 'APIConnectionError' || err.name === 'APIConnectionTimeoutError')) {
    return { status: 504, message: 'Не удалось связаться с OpenAI (сеть или таймаут). Повторите попытку.' };
  }
  return { status: 500, message: `Ошибка при обращении к ИИ${apiMessage ? `: ${apiMessage}` : '.'}` };
}

app.post('/api/chat', requireAuth, chatLimiter, async (req, res) => {
  if (!client) {
    return res.status(503).json({ error: 'На сервере не задан OPENAI_API_KEY. Добавьте переменную окружения и перезапустите сервис.' });
  }

  const parsed = validateChatBody(req.body);
  if (parsed.error) return res.status(400).json({ error: parsed.error });

  const controller = new AbortController();
  let finished = false;
  res.on('close', () => {
    if (!finished) controller.abort(); // клиент нажал «Стоп» или закрыл вкладку — не тратим токены
  });

  let stream;
  try {
    stream = await client.responses.create(
      {
        model: parsed.model,
        instructions: parsed.instructions,
        input: parsed.input,
        stream: true,
        store: false,
      },
      { signal: controller.signal }
    );
  } catch (err) {
    finished = true;
    if (controller.signal.aborted) return undefined;
    const info = describeApiError(err);
    console.error(`[NEON AI] OpenAI error (${err && err.status}):`, err && err.message);
    return res.status(info.status).json({ error: info.message });
  }

  res.status(200);
  res.setHeader('Content-Type', 'text/event-stream; charset=utf-8');
  res.setHeader('Cache-Control', 'no-store, no-transform');
  res.setHeader('Connection', 'keep-alive');
  res.setHeader('X-Accel-Buffering', 'no');
  res.flushHeaders();

  const send = (obj) => {
    if (!res.writableEnded && !res.destroyed) res.write(`data: ${JSON.stringify(obj)}\n\n`);
  };
  const heartbeat = setInterval(() => {
    if (!res.writableEnded && !res.destroyed) res.write(': ping\n\n');
  }, 15000);

  try {
    let gotDone = false;
    for await (const event of stream) {
      switch (event.type) {
        case 'response.output_text.delta':
        case 'response.refusal.delta':
          if (event.delta) send({ type: 'delta', text: event.delta });
          break;
        case 'response.completed':
          gotDone = true;
          send({ type: 'done', usage: (event.response && event.response.usage) || null });
          break;
        case 'response.incomplete': {
          gotDone = true;
          const reason = event.response && event.response.incomplete_details && event.response.incomplete_details.reason;
          send({
            type: 'done',
            incomplete: reason || true,
            usage: (event.response && event.response.usage) || null,
          });
          break;
        }
        case 'response.failed': {
          gotDone = true;
          const e = event.response && event.response.error;
          send({ type: 'error', message: `Ошибка генерации: ${(e && e.message) || 'неизвестная ошибка OpenAI.'}` });
          break;
        }
        case 'error':
          gotDone = true;
          send({ type: 'error', message: `Ошибка OpenAI: ${event.message || 'неизвестная ошибка.'}` });
          break;
        default:
          break;
      }
    }
    if (!gotDone) send({ type: 'done' });
  } catch (err) {
    if (!controller.signal.aborted) {
      console.error('[NEON AI] Ошибка потока:', err && err.message);
      send({ type: 'error', message: describeApiError(err).message });
    }
  } finally {
    finished = true;
    clearInterval(heartbeat);
    if (!res.writableEnded) res.end();
  }
  return undefined;
});

// ---------------------------------------------------------------------------
// 404 и обработчик ошибок
// ---------------------------------------------------------------------------

app.use('/api', (req, res) => {
  res.status(404).json({ error: 'Маршрут не найден.' });
});

app.use((req, res) => {
  res.status(404).type('text/plain').send('404 — не найдено');
});

app.use((err, req, res, next) => {
  console.error('[NEON AI] Необработанная ошибка:', err);
  if (res.headersSent) return next(err);
  return res.status(500).json({ error: 'Внутренняя ошибка сервера.' });
});

// ---------------------------------------------------------------------------
// Запуск
// ---------------------------------------------------------------------------

const server = app.listen(PORT, () => {
  console.log(`[NEON AI] Сервер запущен на порту ${PORT} (${IS_PROD ? 'production' : 'development'}), модель по умолчанию: ${DEFAULT_MODEL}`);
});

// Потоки могут идти долго — не обрываем keep-alive раньше времени.
server.keepAliveTimeout = 65 * 1000;
server.headersTimeout = 66 * 1000;

function shutdown(signal) {
  console.log(`[NEON AI] ${signal}: завершаю работу...`);
  server.close(() => process.exit(0));
  setTimeout(() => process.exit(0), 10000).unref();
}
process.on('SIGTERM', () => shutdown('SIGTERM'));
process.on('SIGINT', () => shutdown('SIGINT'));
