from alembic import context

from inventory_agent.db.tables import metadata

# The database may hold other tables, such as the notebook's `sales`. Leave those alone.
context.configure(
    connection=context.config.attributes["connection"],
    target_metadata=metadata,
    include_name=lambda name, type_, _: type_ != "table" or name in metadata.tables,
)
with context.begin_transaction():
    context.run_migrations()
