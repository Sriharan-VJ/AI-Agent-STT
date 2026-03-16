# import uuid
# from typing import List

# from enum import Enum
# from sqlalchemy.sql import func
# from sqlalchemy.orm import relationship, Mapped
# from sqlalchemy.ext.declarative import declarative_base, declared_attr
# from sqlalchemy.dialects.postgresql import JSONB, UUID
# from sqlalchemy.ext.mutable import MutableDict

# from sqlalchemy import (
#     JSON,
#     Numeric,
#     Text,
#     Table,
#     String,
#     Column,
#     Boolean,
#     Integer,
#     DateTime,
#     ForeignKey,
#     Enum as SqlalchemyEnum,
# )

# Base = declarative_base()


# class DocumentStorageLocation(Enum):
#     RAGFLOW = "RAGFLOW"
#     OPEN_WEBUI = "OPEN_WEBUI"


# class ReactionType(Enum):
#     LIKE = "LIKE"
#     DISLIKE = "DISLIKE"


# class DataSourceType(Enum):
#     SCRAPING = "SCRAPING"
#     DOCUMENTS = "DOCUMENTS"


# class DataSourceStatus(Enum):
#     FAILED = "FAILED"
#     PENDING = "PENDING"
#     COMPLETED = "COMPLETED"
#     INPROGRESS = "INPROGRESS"


# class Status(Enum):
#     INVITED = "INVITED"
#     CONNECTED = "CONNECTED"
#     CLOSED_BY_CUSTOMER = "CLOSED_BY_CUSTOMER"
#     CLOSED_BY_AGENT = "CLOSED_BY_AGENT"


# class CallState(Enum):
#     PICKED = "PICKED"
#     NOT_PICKED = "NOT_PICKED"


# class Role(Base):
#     __tablename__ = "roles"

#     id = Column(Integer, primary_key=True, index=True, autoincrement=True)
#     name = Column(String, nullable=False)
#     created_at = Column(DateTime(timezone=True), server_default=func.now())
#     updated_at = Column(DateTime(timezone=True), onupdate=func.now())
#     deleted_at = Column(DateTime(timezone=True), nullable=True)

#     users: Mapped[List["User"]] = relationship("User", back_populates="role")


# class User(Base):
#     __tablename__ = "users"

#     id = Column(Integer, primary_key=True, index=True, autoincrement=True)
#     first_name = Column(String)
#     last_name = Column(String)
#     email = Column(String, unique=True, index=True)
#     phone_number = Column(String, nullable=True)
#     role_id = Column(Integer, ForeignKey("roles.id"))
#     role: Mapped["Role"] = relationship("Role", back_populates="users")
#     encrypted_password = Column(String)
#     access_token = Column(String)
#     is_currently_logged_in = Column(Boolean, default=False)
#     current_sign_in_at = Column(DateTime(timezone=True), server_default=func.now())
#     last_sign_in_at = Column(DateTime(timezone=True))
#     current_sign_in_ip = Column(String)
#     last_sign_in_ip = Column(String)
#     sign_in_count = Column(Integer, default=0)
#     is_plan_expired = Column(Boolean, default=False)
#     confirmed_at = Column(DateTime(timezone=True))
#     created_at = Column(DateTime(timezone=True), server_default=func.now())
#     updated_at = Column(DateTime(timezone=True), onupdate=func.now())
#     deleted_at = Column(DateTime(timezone=True), nullable=True)

#     created_by = Column(Integer, ForeignKey("users.id"), nullable=True)
#     creator = relationship("User", remote_side=[id])

#     chatbots = relationship("Chatbot", back_populates="user")
#     subscriptions = relationship("UserSubscription", back_populates="user")
#     agent_user_chatbots = relationship(
#         "Chatbot", secondary="agent_chatbots", back_populates="users"
#     )
#     agent_user_rooms = relationship(
#         "Room", secondary="agent_rooms", back_populates="users"
#     )
#     payment_transactions = relationship("PaymentTransaction", back_populates="user")
#     transaction_registrations = relationship(
#         "TransactionRegistration", back_populates="user"
#     )
#     chat_messages = relationship("RoomChatMessage", back_populates="created_by_agent")



# class Chatbot(Base):
#     __tablename__ = "chatbots"

#     id = Column(Integer, primary_key=True, index=True, autoincrement=True)
#     name = Column(String)
#     bot_id = Column(UUID(as_uuid=True), default=uuid.uuid4, nullable=False)
#     access_token = Column(Text)
#     sharable_url_link = Column(Text)
#     user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
#     created_at = Column(DateTime(timezone=True), server_default=func.now())
#     updated_at = Column(DateTime(timezone=True), onupdate=func.now())
#     deleted_at = Column(DateTime(timezone=True), nullable=True)

#     user: Mapped["User"] = relationship("User", back_populates="chatbots")
#     conversations = relationship("Conversations", back_populates="chatbot")
#     knowledge_bases = relationship("KnowledgeBase", back_populates="chatbot")
#     documents = relationship("Document", back_populates="chatbot")
#     chatbot_profiles: Mapped[List["ChatbotProfile"]] = relationship(
#         "ChatbotProfile", back_populates="chatbot"
#     )
#     forms: Mapped[List["Form"]] = relationship("Form", back_populates="chatbot")
#     chatbot_rooms = relationship("Room", back_populates="chatbot")
#     users = relationship(
#         "User", secondary="agent_chatbots", back_populates="agent_user_chatbots"
#     )
#     whatsapp_client_configuration: Mapped["WhatsAppClientConfiguration"] = relationship(
#         "WhatsAppClientConfiguration", back_populates="chatbot", uselist=False
#     )


# class Form(Base):
#     __tablename__ = "forms"

#     id = Column(Integer, primary_key=True, index=True, autoincrement=True)
#     name = Column(String, nullable=True)  # It might be needed sometime
#     is_enabled = Column(Boolean, default=True, nullable=False)
#     trigger_on_chat_history_count = Column(
#         Integer, nullable=True
#     )  # Specify the chat history count
#     chatbot_id = Column(Integer, ForeignKey("chatbots.id"), nullable=False)

#     created_at = Column(DateTime(timezone=True), server_default=func.now())
#     updated_at = Column(DateTime(timezone=True), onupdate=func.now())
#     deleted_at = Column(DateTime(timezone=True), nullable=True)

#     chatbot: Mapped["Chatbot"] = relationship("Chatbot", back_populates="forms")


# class Conversations(Base):
#     __tablename__ = "conversations"
#     id = Column(
#         Integer, unique=True, nullable=False, autoincrement=True, primary_key=True
#     )
#     conversation_id = Column(UUID(as_uuid=True), default=uuid.uuid4, nullable=False)
#     short_desc = Column(String, nullable=True)
#     chatbot_id = Column(Integer, ForeignKey("chatbots.id"), nullable=False)
#     language_id = Column(Integer, ForeignKey("languages.id"), nullable=True)
#     conversation_via = Column(String, default="WEB", nullable=False)

#     created_at = Column(DateTime(timezone=True), server_default=func.now())
#     updated_at = Column(DateTime(timezone=True), onupdate=func.now())
#     deleted_at = Column(DateTime(timezone=True), nullable=True)

#     chatbot: Mapped["Chatbot"] = relationship("Chatbot", back_populates="conversations")
#     conversation_summaries = relationship(
#         "ConversationSummary", back_populates="conversation"
#     )
#     customers: Mapped[List["Customer"]] = relationship(
#         "Customer", back_populates="conversation"
#     )

#     language: Mapped["Language"] = relationship("Language")
#     chat_messages = relationship("ChatMessages", back_populates="conversation")
#     rooms = relationship("Room", back_populates="conversation")


# class ChatMessages(Base):
#     __tablename__ = "chat_messages"
#     id = Column(
#         Integer, unique=True, nullable=False, autoincrement=True, primary_key=True
#     )
#     conversation_id = Column(ForeignKey("conversations.id"), nullable=False)

#     actual_prompt = Column(Text, nullable=True)
#     user_prompt = Column(Text, nullable=True)
#     actual_prompt_response = Column(Text, nullable=True)
#     prompt_response = Column(Text, nullable=True)
#     reaction = Column(SqlalchemyEnum(ReactionType), nullable=True)
#     audio_url = Column(String, nullable=True)

#     created_at = Column(DateTime(timezone=True), server_default=func.now())
#     updated_at = Column(DateTime(timezone=True), onupdate=func.now())
#     deleted_at = Column(DateTime(timezone=True), nullable=True)

#     conversation: Mapped["Conversations"] = relationship(
#         "Conversations", back_populates="chat_messages"
#     )


# class KnowledgeBase(Base):
#     __tablename__ = "knowledge_bases"
#     id = Column(Integer, primary_key=True, index=True, autoincrement=True)
#     name = Column(String, nullable=False)
#     chatbot_id = Column(Integer, ForeignKey("chatbots.id"), nullable=True)

#     created_at = Column(DateTime(timezone=True), server_default=func.now())
#     updated_at = Column(DateTime(timezone=True), onupdate=func.now())
#     deleted_at = Column(DateTime(timezone=True), nullable=True)

#     chatbot = relationship("Chatbot", back_populates="knowledge_bases")
#     data_sources = relationship("DataSource", back_populates="knowledge_base")


# class DataSource(Base):
#     __tablename__ = "data_sources"

#     id = Column(Integer, primary_key=True, autoincrement=True)
#     name = Column(String, nullable=False)
#     type = Column(
#         SqlalchemyEnum(DataSourceType), nullable=False
#     )  # Type of the data source (e.g., 'scraping', 'document', etc.)
#     kb_id = Column(Integer, ForeignKey("knowledge_bases.id"))

#     knowledge_base = relationship("KnowledgeBase", back_populates="data_sources")

#     created_at = Column(DateTime(timezone=True), server_default=func.now())
#     updated_at = Column(DateTime(timezone=True), onupdate=func.now())
#     deleted_at = Column(DateTime(timezone=True), nullable=True)

#     @declared_attr
#     def __mapper_args__(cls):
#         if cls.__name__ == "DataSource":
#             return {"polymorphic_identity": "data_source", "polymorphic_on": cls.type}
#         else:
#             return {"polymorphic_identity": cls.__name__.lower()}


# class ScrapingDataSource(DataSource):
#     __tablename__ = "scraping_data_sources"
#     # Renamed 'id' columns to 'scraping_id' and 'document_id' to avoid conflicts with
#     # the inherited 'id' column from the base class and to prevent ambiguity in column
#     # management. Using the same name for columns in inherited classes can cause issues.
#     scraping_id = Column(Integer, primary_key=True, autoincrement=True)

#     data_source_id = Column(Integer, ForeignKey("data_sources.id"), primary_key=True)
#     base_url = Column(String, nullable=False)
#     selected_urls = Column(JSONB, nullable=False)  # JSON field to store selected URLs
#     status = Column(SqlalchemyEnum(DataSourceStatus), default=DataSourceStatus.PENDING)
#     progress_desc = Column(Text, nullable=True)

#     __mapper_args__ = {"polymorphic_identity": DataSourceType.SCRAPING}


# class DocumentDataSource(DataSource):
#     __tablename__ = "document_data_source"

#     # Renamed 'id' columns to 'document_id' and 'document_id' to avoid conflicts with
#     # the inherited 'id' column from the base class and to prevent ambiguity in column
#     # management. Using the same name for columns in inherited classes can cause issues.
#     document_id = Column(Integer, primary_key=True, autoincrement=True)

#     data_source_id = Column(Integer, ForeignKey("data_sources.id"), primary_key=True)
#     file_size = Column(Integer, nullable=False)
#     file_type = Column(String, nullable=False)
#     status = Column(SqlalchemyEnum(DataSourceStatus), default=DataSourceStatus.PENDING)
#     progress_desc = Column(Text, nullable=True)

#     __mapper_args__ = {"polymorphic_identity": DataSourceType.DOCUMENTS}


# class Document(Base):
#     __tablename__ = "documents"
#     id = Column(
#         Integer, unique=True, nullable=False, autoincrement=True, primary_key=True
#     )
#     file_name = Column(String, nullable=True)
#     type = Column(String, nullable=True)
#     chatbot_id = Column(Integer, ForeignKey("chatbots.id"), nullable=False)
#     data_source_id = Column(Integer, ForeignKey("data_sources.id"), nullable=False)
#     storage_location = Column(SqlalchemyEnum(DocumentStorageLocation), nullable=False)

#     ragflow_doc_id = Column(String, nullable=True)
#     open_webui_doc_id = Column(
#         String, nullable=True
#     )  # Collection Name is Considered as DocID

#     created_at = Column(DateTime(timezone=True), server_default=func.now())
#     updated_at = Column(DateTime(timezone=True), onupdate=func.now())
#     deleted_at = Column(DateTime(timezone=True), nullable=True)

#     chatbot: Mapped["Chatbot"] = relationship("Chatbot", back_populates="documents")


# class ConversationSummary(Base):
#     __tablename__ = "conversation_summaries"

#     id = Column(Integer, primary_key=True, autoincrement=True)
#     summary = Column(Text, nullable=False)
#     conversation_id = Column(Integer, ForeignKey("conversations.id"), nullable=False)
#     created_at = Column(DateTime(timezone=True), server_default=func.now())
#     updated_at = Column(DateTime(timezone=True), onupdate=func.now())
#     deleted_at = Column(DateTime(timezone=True), nullable=True)

#     conversation = relationship(
#         "Conversations", back_populates="conversation_summaries"
#     )


# class Customer(Base):
#     __tablename__ = "customers"

#     id = Column(Integer, primary_key=True, autoincrement=True)
#     name = Column(String, nullable=False)
#     email = Column(String, nullable=False)
#     phone_no = Column(String, nullable=True)
#     conversation_id = Column(Integer, ForeignKey("conversations.id"), nullable=False)
#     created_at = Column(DateTime(timezone=True), server_default=func.now())
#     updated_at = Column(DateTime(timezone=True), onupdate=func.now())
#     deleted_at = Column(DateTime(timezone=True), nullable=True)

#     conversation = relationship("Conversations", back_populates="customers")
#     chat_messages = relationship("RoomChatMessage", back_populates="created_by_customer")


# class Language(Base):
#     __tablename__ = "languages"

#     id = Column(Integer, primary_key=True, autoincrement=True)
#     name = Column(String, nullable=False)
#     code = Column(String, nullable=False)
#     created_at = Column(DateTime(timezone=True), server_default=func.now())
#     updated_at = Column(DateTime(timezone=True), onupdate=func.now())
#     deleted_at = Column(DateTime(timezone=True), nullable=True)

#     chatbot_profiles = relationship(
#         "ChatbotProfile",
#         secondary="chatbot_profile_languages",
#         back_populates="languages",
#     )


# chatbot_profile_languages = Table(
#     "chatbot_profile_languages",
#     Base.metadata,
#     Column(
#         "chatbot_profile_id",
#         Integer,
#         ForeignKey("chatbot_profiles.id"),
#         primary_key=True,
#     ),
#     Column("language_id", Integer, ForeignKey("languages.id"), primary_key=True),
# )


# class ChatbotProfile(Base):
#     __tablename__ = "chatbot_profiles"

#     id = Column(Integer, primary_key=True, autoincrement=True)
#     chatbot_id = Column(Integer, ForeignKey("chatbots.id"), nullable=False)
#     title = Column(String, nullable=False)
#     description = Column(Text, nullable=True)
#     profile_image_url = Column(Text, nullable=True)
#     color_attributes = Column(JSONB, nullable=True)
#     system_prompt = Column(Text, nullable=True)
#     created_at = Column(DateTime(timezone=True), server_default=func.now())
#     updated_at = Column(DateTime(timezone=True), onupdate=func.now())
#     deleted_at = Column(DateTime(timezone=True), nullable=True)

#     chatbot: Mapped["Chatbot"] = relationship(
#         "Chatbot", back_populates="chatbot_profiles"
#     )
#     languages: Mapped[List["Language"]] = relationship(
#         "Language",
#         secondary=chatbot_profile_languages,
#         back_populates="chatbot_profiles",
#     )


# class SubscriptionPlan(Base):
#     __tablename__ = "subscription_plans"

#     id = Column(Integer, primary_key=True, autoincrement=True)
#     name = Column(String, nullable=False, unique=True)

#     plan_amount = Column(
#         Numeric(10, 2), default=0
#     )  # Supports two decimal places for the amount
#     currency = Column(
#         String(3), nullable=True, default="INR"
#     )  # ISO currency code (e.g., 'INR', 'USD')
#     exp_days = Column(Integer, default=30, nullable=True)
#     created_at = Column(DateTime(timezone=True), server_default=func.now())
#     updated_at = Column(DateTime(timezone=True), onupdate=func.now())
#     deleted_at = Column(DateTime(timezone=True), nullable=True)
#     features: Mapped[List["SubscriptionFeature"]] = relationship(
#         "SubscriptionFeature", back_populates="plan"
#     )
#     user_subscriptions: Mapped[List["UserSubscription"]] = relationship(
#         "UserSubscription", back_populates="plan"
#     )


# class SubscriptionFeature(Base):
#     __tablename__ = "subscription_features"

#     id = Column(Integer, primary_key=True, autoincrement=True)
#     plan_id = Column(Integer, ForeignKey("subscription_plans.id"), nullable=False)
#     feature_name = Column(String, nullable=False)
#     feature_value = Column(
#         String, nullable=False
#     )  # Value for the feature (e.g., number of chatbots or API requests)
#     feature_label_name = Column(String, nullable=False)
#     created_at = Column(DateTime(timezone=True), server_default=func.now())
#     updated_at = Column(DateTime(timezone=True), onupdate=func.now())
#     deleted_at = Column(DateTime(timezone=True), nullable=True)

#     plan: Mapped["SubscriptionPlan"] = relationship(
#         "SubscriptionPlan", back_populates="features"
#     )


# class UserSubscription(Base):
#     __tablename__ = "user_subscriptions"

#     id = Column(Integer, primary_key=True, autoincrement=True)
#     user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
#     is_paid = Column(Boolean, default=False)
#     subscription_date = Column(DateTime(timezone=True), server_default=func.now())
#     subscription_exp_date = Column(DateTime(timezone=True))
#     plan_id = Column(
#         Integer, ForeignKey("subscription_plans.id"), default=1
#     )  # Assuming '1' is the ID for the 'Basic' plan
#     plan_feature = Column(
#         MutableDict.as_mutable(JSON)
#     )  # {"api_request": 10, "chatbot_count": 2}
#     created_at = Column(DateTime(timezone=True), server_default=func.now())
#     updated_at = Column(DateTime(timezone=True), onupdate=func.now())
#     deleted_at = Column(DateTime(timezone=True), nullable=True)

#     # Relationships
#     user: Mapped["User"] = relationship("User", back_populates="subscriptions")
#     plan: Mapped["SubscriptionPlan"] = relationship(
#         "SubscriptionPlan", back_populates="user_subscriptions"
#     )


# class Room(Base):
#     __tablename__ = "rooms"
#     id = Column(Integer, primary_key=True, autoincrement=True)
#     room_id = Column(String(20), nullable=True)
#     status = Column(SqlalchemyEnum(Status), nullable=False, default=Status.INVITED)
#     conversation_id = Column(Integer, ForeignKey("conversations.id"), nullable=False)
#     chatbot_id = Column(Integer, ForeignKey("chatbots.id"), nullable=False)
#     call_status = Column(
#         SqlalchemyEnum(CallState), nullable=True, default=CallState.NOT_PICKED
#     )
#     queue_number = Column(Integer, nullable=True, default=0)

#     created_at = Column(DateTime(timezone=True), server_default=func.now())
#     updated_at = Column(DateTime(timezone=True), onupdate=func.now())
#     deleted_at = Column(DateTime(timezone=True), nullable=True)

#     # Relationships
#     conversation: Mapped["Conversations"] = relationship(
#         "Conversations", back_populates="rooms"
#     )
#     chatbot: Mapped["Chatbot"] = relationship("Chatbot", back_populates="chatbot_rooms")
#     users = relationship(
#         "User", secondary="agent_rooms", back_populates="agent_user_rooms"
#     )
#     chat_messages = relationship("RoomChatMessage", back_populates="room")


# class AgentChatbot(Base):
#     __tablename__ = "agent_chatbots"

#     agent_id = Column(Integer, ForeignKey("users.id"), primary_key=True)
#     chatbot_id = Column(Integer, ForeignKey("chatbots.id"), primary_key=True)
#     created_at = Column(DateTime(timezone=True), server_default=func.now())
#     updated_at = Column(DateTime(timezone=True), onupdate=func.now())
#     deleted_at = Column(DateTime(timezone=True), nullable=True)


# class AgentRoom(Base):
#     __tablename__ = "agent_rooms"

#     agent_id = Column(Integer, ForeignKey("users.id"), primary_key=True)
#     room_id = Column(Integer, ForeignKey("rooms.id"), primary_key=True)
#     created_at = Column(DateTime(timezone=True), server_default=func.now())
#     updated_at = Column(DateTime(timezone=True), onupdate=func.now())
#     deleted_at = Column(DateTime(timezone=True), nullable=True)


# class PaymentTransaction(Base):
#     __tablename__ = "payment_transactions"

#     id = Column(Integer, primary_key=True, autoincrement=True)
#     user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
#     plan_id = Column(Integer, nullable=True)
#     status = Column(String(255), nullable=False)
#     order_id = Column(String(255), nullable=True)
#     amount = Column(Numeric(10, 2), nullable=True)
#     payment_key = Column(String(255), nullable=True)
#     error_code = Column(String(255), nullable=True)
#     created_at = Column(DateTime(timezone=True), server_default=func.now())
#     updated_at = Column(DateTime(timezone=True), onupdate=func.now())
#     deleted_at = Column(DateTime(timezone=True), nullable=True)
#     payment_method = Column(String(50), nullable=True)
#     currency = Column(String(25), nullable=True)
#     is_cancelled = Column(Boolean, default=False)

#     user = relationship("User", back_populates="payment_transactions")
#     transaction_registrations = relationship(
#         "TransactionRegistration", back_populates="payment_transaction"
#     )


# class Transaction(Base):
#     __tablename__ = "transactions"

#     id = Column(Integer, primary_key=True, autoincrement=True)
#     user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
#     status = Column(String(50), nullable=False, default="in_progress")
#     plan_id = Column(Integer, nullable=True)
#     type = Column(String(100), nullable=False, default="create")
#     created_at = Column(DateTime(timezone=True), server_default=func.now())
#     updated_at = Column(DateTime(timezone=True), onupdate=func.now())


# class TransactionRegistration(Base):
#     __tablename__ = "transaction_registrations"

#     id = Column(Integer, primary_key=True, autoincrement=True)
#     user_id = Column(Integer, ForeignKey("users.id"), nullable=False)
#     payment_transaction_id = Column(
#         Integer, ForeignKey("payment_transactions.id"), nullable=False
#     )
#     payment_key = Column(String(255), nullable=True)
#     response = Column(JSONB, nullable=False)
#     created_at = Column(DateTime(timezone=True), server_default=func.now())
#     updated_at = Column(DateTime(timezone=True), onupdate=func.now())

#     payment_transaction = relationship(
#         "PaymentTransaction", back_populates="transaction_registrations"
#     )
#     user = relationship("User", back_populates="transaction_registrations")


# class WhatsAppClientConfiguration(Base):
#     __tablename__ = "whatsapp_client_configurations"

#     id = Column(Integer, primary_key=True, autoincrement=True)
#     sid = Column(String, nullable=False)
#     whatsapp_number = Column(String, nullable=False)
#     auth_token = Column(Text, nullable=False)
#     chatbot_id = Column(Integer, ForeignKey("chatbots.id"), nullable=False)
#     whatsapp_url_link = Column(Text)

#     created_at = Column(DateTime(timezone=True), server_default=func.now())
#     updated_at = Column(DateTime(timezone=True), onupdate=func.now())
#     deleted_at = Column(DateTime(timezone=True), nullable=True)

#     chatbot: Mapped["Chatbot"] = relationship(
#         "Chatbot", back_populates="whatsapp_client_configuration"
#     )


# class RoomChatMessage(Base):
#     __tablename__ = "room_chat_messages"
    
#     id = Column(Integer, primary_key=True, autoincrement=True)
#     message = Column(Text, nullable=False)
#     room_id = Column(Integer, ForeignKey("rooms.id"), nullable=False)
    
#     created_at = Column(DateTime(timezone=True), server_default=func.now())
#     updated_at = Column(DateTime(timezone=True), onupdate=func.now())
#     deleted_at = Column(DateTime(timezone=True), nullable=True)

#     # Relationships
#     room = relationship("Room", back_populates="chat_messages")

#     # Foreign keys for agent and customer
#     created_by_agent_id = Column(Integer, ForeignKey("users.id"), nullable=True)
#     created_by_customer_id = Column(Integer, ForeignKey("customers.id"), nullable=True)

#     # Relationships with agent or Customer
#     created_by_agent = relationship("User", back_populates="chat_messages")
#     created_by_customer = relationship("Customer", back_populates="chat_messages")
