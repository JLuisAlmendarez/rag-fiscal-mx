-- Deshace 006: quita la RMF con sus chunks y aristas, y regresa la regla anterior.
DELETE FROM referencias WHERE origen_ordenamiento = 'RMF' OR destino_ordenamiento = 'RMF';
DELETE FROM chunks WHERE ordenamiento = 'RMF';
DELETE FROM ordenamientos WHERE clave = 'RMF';
ALTER TABLE ordenamientos
    DROP CONSTRAINT ordenamientos_reglamenta_check,
    ADD CONSTRAINT ordenamientos_reglamenta_check
        CHECK ((nivel IN ('ley', 'externa')) = (reglamenta_a IS NULL));
