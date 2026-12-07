-- 005_consumo_modelo: con qué modelo se respondió cada pregunta.
-- depends: 004_consumo

-- Las filas anteriores son todas de Haiku (el único modelo de Chainlit y la API hasta
-- aquí). El valor por omisión solo llena esas filas: después se quita, para que cada
-- registro nuevo tenga que decir su modelo.
ALTER TABLE consumo ADD COLUMN modelo text NOT NULL DEFAULT 'claude-haiku-5-5';
ALTER TABLE consumo ALTER COLUMN modelo DROP DEFAULT;
