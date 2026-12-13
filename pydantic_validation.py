from pydantic import BaseModel, Field

class User(BaseModel):
    id: int
    name: str = Field(min_length=2, max_length=50,description='users full name', examples= ['arda','rozana'])
    age: int = Field(ge=0,  le = 120)

user= User(
    id='1', name='Rama', age='22'
)
