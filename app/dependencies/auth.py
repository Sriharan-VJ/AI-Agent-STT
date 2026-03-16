# from jose import jwt, JWTError
# from fastapi import Depends, HTTPException, status
# from sqlalchemy.orm import Session
# from fastapi.security import OAuth2PasswordBearer


# from config.models import User
# from config.database import get_db
# from config.settings import ALGORITHM, SECRET_KEY
# from config.constants import ACCESS_LEVEL
# from services.user_service import get_user_by_email
# from exceptions.custom_errors import UnauthorizedException

# oauth2_scheme = OAuth2PasswordBearer(tokenUrl="login", auto_error=False)


# def get_current_user(
#     token: str = Depends(oauth2_scheme), db: Session = Depends(get_db)
# ) -> User:
#     try:
#         if not token:
#             raise UnauthorizedException("You need to sign in to access this page")
#         payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
#         email: str = payload.get("email")
#         if not email:
#             raise HTTPException(
#                 status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid credentials"
#             )
#     except JWTError:
#         raise HTTPException(
#             status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid access token"
#         )

#     user = get_user_by_email(email, db)
#     if not user:
#         raise HTTPException(
#             status_code=status.HTTP_401_UNAUTHORIZED, detail="User not found"
#         )

#     if user.access_token != token:
#         raise UnauthorizedException("Session has expired")

#     return user


# class AuthenticateUser:
#     def __init__(self, allowed_roles: list[ACCESS_LEVEL]):
#         self.allowed_roles = allowed_roles

#     def __call__(
#         self, user: User = Depends(get_current_user), db: Session = Depends(get_db)
#     ):
#         if user.role.name not in self.allowed_roles:
#             raise HTTPException(
#                 status_code=status.HTTP_403_FORBIDDEN,
#                 detail="You do not have the necessary permissions to access this resource.",
#             )
#         return user
