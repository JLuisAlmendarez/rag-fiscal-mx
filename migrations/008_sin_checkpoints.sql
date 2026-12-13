-- 008_sin_checkpoints: los chats no se guardan en la base.
-- depends: 007_intentos_login

-- Una versión anterior de app.migrate creaba estas tablas de LangGraph. La memoria del chat
-- vive en RAM (app/agente/grafo.py), así que sobran. Donde nunca existieron, no hace nada.
DROP TABLE IF EXISTS checkpoint_writes, checkpoint_blobs, checkpoints, checkpoint_migrations;
